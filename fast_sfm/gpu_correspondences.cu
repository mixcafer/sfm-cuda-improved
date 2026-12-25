// Project scene landmarks through matched keypoints; independent poses are
// resected in parallel. No per-image lists or lengths leave device memory.
#include <cuda_runtime.h>
#include <cmath>

namespace {
using Key = unsigned long long;
struct Match {
    float a, b, u, v, q;
};
struct Obs {
    double i, p, x, y;
};
struct V {
    double x, y, z;
};
struct Cam {
    double a[12];
};
__device__ V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ double dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ V cross(V a, V b) {
    return {a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - b.x * a.y};
}
__device__ V world(const Cam &c, V y) {
    const double *a = c.a;
    return {a[0] * y.x + a[4] * y.y + a[8] * y.z, a[1] * y.x + a[5] * y.y + a[9] * y.z,
            a[2] * y.x + a[6] * y.y + a[10] * y.z};
}
__device__ V ray(const Cam &c, float2 q, const double *K) {
    return world(c, {(q.x - K[2]) / K[0], (q.y - K[5]) / K[4], 1});
}
__device__ V centre(const Cam &c) {
    return world(c, {-c.a[3], -c.a[7], -c.a[11]});
}
__global__ void lookup(int P, const Obs *obs, const int *ids, const int *counts, int *track, int *support) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= counts[1])
        return;
    int k = obs[t].p;
    track[int(obs[t].i) * P + ids[t]] = k;
    atomicAdd(support + k, 1);
}
__device__ void offer(Key *votes, int query, int id, float q, const int *support) {
    if (id < 0 || support[id] < 2)
        return;
    float score = q * (1.f + .16f * fminf(5.f, log2f(float(support[id]))));
    atomicMax(votes + query, (Key(__float_as_uint(score)) << 32) | unsigned(id + 1));
}
__global__ void vote(int P, const Match *pairs, const int *written, const int *track, const int *support,
                     Key *votes) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= *written)
        return;
    auto m = pairs[t];
    int u = int(m.a) * P + int(m.u), v = int(m.b) * P + int(m.v);
    offer(votes, u, track[v], m.q, support);
    offer(votes, v, track[u], m.q, support);
}
__global__ void compact(int n, const Key *votes, int *pid) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n)
        pid[t] = int(unsigned(votes[t])) - 1;
}
// Test every tentative correspondence after global pose refinement.
__global__ void geometry(int P, const float2 *xy, const Cam *p, const double *K, const Match *matches,
                         const int *written, unsigned char *mask, double tol) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= *written)
        return;
    Match m = matches[t];
    int i = m.a, j = m.b;
    V a = ray(p[i], xy[i * P + int(m.u)], K), b = ray(p[j], xy[j * P + int(m.v)], K);
    V d = centre(p[j]) - centre(p[i]);
    V c = cross(a, b);
    double aa = dot(a, a), bb = dot(b, b), ab = dot(a, b), ad = dot(a, d), bd = dot(b, d);
    double depthA = bb * ad - ab * bd, depthB = ab * ad - aa * bd;
    V x = cross(d, a), y = cross(d, b);
    double r = dot(c, d);
    mask[t] = depthA > 0 && depthB > 0 && dot(c, c) > .000025 * aa * bb &&
              r * r < tol * tol * (dot(x, x) + dot(y, y)) / (K[0] * K[4]);
}
} // namespace
extern "C" int build_pnp(int n, int P, int M, const void *matches, const int *size, const void *obs,
                         const int *ids, const int *counts, int *out, void *stream) {
    auto st = static_cast<cudaStream_t>(stream);
    int len = n * P;
    Key *votes = nullptr;
    auto e = cudaMallocAsync(&votes, len * (sizeof(Key) + 2 * sizeof(int)), st);
    if (e != cudaSuccess)
        return int(e);
    int *track = reinterpret_cast<int *>(votes + len);
    int *support = track + len;
    cudaMemsetAsync(votes, 0, len * sizeof(Key), st);
    cudaMemsetAsync(track, 255, len * sizeof(int), st);
    cudaMemsetAsync(support, 0, len * sizeof(int), st);
    lookup<<<(len + 255) / 256, 256, 0, st>>>(P, static_cast<const Obs *>(obs), ids, counts, track,
                                              support);
    vote<<<(M + 255) / 256, 256, 0, st>>>(P, static_cast<const Match *>(matches), size, track, support,
                                          votes);
    compact<<<(len + 255) / 256, 256, 0, st>>>(len, votes, out);
    cudaFreeAsync(votes, st);
    return int(cudaGetLastError());
}
extern "C" int epipolar(int P, int M, const float2 *xy, const void *poses, const double *K,
                        const void *matches, const int *size, unsigned char *inlier, float tol,
                        void *stream) {
    auto st = static_cast<cudaStream_t>(stream);
    geometry<<<(M + 255) / 256, 256, 0, st>>>(P, xy, static_cast<const Cam *>(poses), K,
                                              static_cast<const Match *>(matches), size, inlier, tol);
    return int(cudaGetLastError());
}

// The stricter ratio is used for scene initialization. The full .8 matches
// remain available to the later guided pass after camera estimation.
namespace {
__global__ void strong_counts(int L, const Match *m, const int *offsets, int *cuts, float ratio) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L)
        return;
    int k = 0;
    for (int j = offsets[t]; j < offsets[t + 1]; j++)
        k += m[j].q > 1.f - ratio;
    cuts[t + 1] = k;
    if (!t)
        cuts[0] = 0;
}
__global__ void strong_scatter(int L, const Match *m, const int *offsets, Match *dst, const int *cuts,
                               float ratio) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L)
        return;
    int w = cuts[t];
    for (int j = offsets[t]; j < offsets[t + 1]; j++)
        if (m[j].q > 1.f - ratio)
            dst[w++] = m[j];
}
} // namespace
#include <cub/device/device_scan.cuh>
extern "C" int strong_matches(int L, const void *matches, const int *input, void *output, int *cuts,
                              float ratio, void *stream) {
    auto st = static_cast<cudaStream_t>(stream);
    auto m = static_cast<const Match *>(matches);
    strong_counts<<<(L + 127) / 128, 128, 0, st>>>(L, m, input, cuts, ratio);
    void *tmp = nullptr;
    size_t bytes = 0;
    auto err = cub::DeviceScan::InclusiveSum(tmp, bytes, cuts, cuts, L + 1, st);
    if (err)
        return int(err);
    if ((err = cudaMallocAsync(&tmp, bytes, st)))
        return int(err);
    err = cub::DeviceScan::InclusiveSum(tmp, bytes, cuts, cuts, L + 1, st);
    cudaFreeAsync(tmp, st);
    if (err)
        return int(err);
    strong_scatter<<<(L + 127) / 128, 128, 0, st>>>(L, m, input, static_cast<Match *>(output), cuts, ratio);
    return int(cudaGetLastError());
}
