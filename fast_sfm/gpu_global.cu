// All-device rotation averaging and global translation initialization.
// Each reweighting step factors one anchored graph Laplacian for three RHS.
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <algorithm>
#include <mutex>
#include <cmath>
namespace {
struct V {
    double x, y, z;
};
struct R {
    double d[9];
};
struct Edge {
    R r;
    V t;
    double depth, count;
};
struct Pose {
    double a[12];
};
__device__ V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ V operator*(V a, double b) {
    return {a.x * b, a.y * b, a.z * b};
}
__device__ double dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ V mv(R m, V v) {
    double *a = m.d;
    return {a[0] * v.x + a[1] * v.y + a[2] * v.z, a[3] * v.x + a[4] * v.y + a[5] * v.z,
            a[6] * v.x + a[7] * v.y + a[8] * v.z};
}
__device__ R mul(R a, R b) {
    R r;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int k = i / 3 * 3, j = i % 3;
        r.d[i] = a.d[k] * b.d[j] + a.d[k + 1] * b.d[j + 3] + a.d[k + 2] * b.d[j + 6];
    }
    return r;
}
__device__ R inv(R m) {
    double *a = m.d;
    return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}
__device__ V logarithm(R m) {
    double *a = m.d;
    V v = {a[7] - a[5], a[2] - a[6], a[3] - a[1]};
    double s = sqrt(dot(v, v)), c = a[0] + a[4] + a[8] - 1;
    if (s < 1e-9 && c < 0)
        return V{3.14159265, 0, 0};
    return v * (s < 1e-9 ? .5 : atan2(s, c) / s);
}
__device__ R exponential(V v) {
    double x = v.x, y = v.y, z = v.z, t = sqrt(dot(v, v));
    double a = t < 1e-8 ? 1. : sin(t) / t, b = t < 1e-8 ? .5 : (1. - cos(t)) / (t * t);
    return {1 - b * (y * y + z * z), b * x * y - a * z,       b * x * z + a * y,
            b * x * y + a * z,       1 - b * (x * x + z * z), b * y * z - a * x,
            b * x * z - a * y,       b * y * z + a * x,       1 - b * (x * x + y * y)};
}
__device__ int pairid(int i, int j, int n) {
    if (j < i) {
        int k = i;
        i = j;
        j = k;
    }
    return i * (2 * n - i - 1) / 2 + j - i - 1;
}
__device__ double weight(const Edge &e) {
    return e.count >= 12 && e.depth > 0 && isfinite(e.depth)
               ? sqrt(fmin(500., e.count)) * fmin(1., e.depth / .055)
               : 0.;
}
__global__ void seed(int n, const Edge *edges, R *rotations, int *valid, int *root) {
    // Prim's maximum-confidence spanning tree on the largest component.
    __shared__ int group[1024], size[1024], prev[1024], order[1024];
    __shared__ double w[1024];
    int i = threadIdx.x;
    group[i] = i;
    size[i] = 0;
    prev[i] = -1;
    __syncthreads();
    if (i < n)
        for (int j = i + 1; j < n; ++j) {
            if (weight(edges[pairid(i, j, n)]) <= 0)
                continue;
            int a = i, b = j;
            while (a != b) {
                while (group[a] != a)
                    a = group[a];
                while (group[b] != b)
                    b = group[b];
                if (a == b)
                    break;
                int hi = max(a, b), lo = min(a, b);
                int old = atomicMin(group + hi, lo);
                if (old == hi)
                    break;
                a = old;
                b = lo;
            }
        }
    __syncthreads();
    int a = i;
    while (group[a] != a)
        a = group[a];
    if (i < n)
        atomicAdd(size + a, 1);
    __syncthreads();
    if (i == 0) {
        int r = 0;
        for (int j = 1; j < n; ++j)
            if (size[j] > size[r])
                r = j;
        *root = r;
        rotations[r] = R{1, 0, 0, 0, 1, 0, 0, 0, 1};
    }
    __syncthreads();
    int r = *root;
    bool live = i < n && a == r;
    if (i < n)
        valid[i] = live;
    int cur = r;
    double best = 0;
    bool used = !live;
    for (int k = 1; k < size[r]; k++) {
        if (cur == i)
            used = true;
        if (!used) {
            double score = weight(edges[pairid(cur, i, n)]);
            if (score > best) {
                prev[i] = cur;
                best = score;
            }
        }
        w[i] = used ? -1. : best;
        order[i] = i;
        __syncthreads();
        for (int b = blockDim.x / 2; b; b /= 2) {
            if (i < b && w[i + b] > w[i]) {
                w[i] = w[i + b];
                order[i] = order[i + b];
            }
            __syncthreads();
        }
        cur = order[0];
        __syncthreads();
        if (cur == i && prev[i] >= 0) {
            int from = prev[i];
            R q = edges[pairid(from, i, n)].r;
            rotations[i] = mul(from < i ? q : inv(q), rotations[from]);
        }
        __syncthreads();
    }
}
__global__ void normal(int n, const Edge *edges, const R *rot, const V *c, const int *valid,
                       const int *root, double sigma, int mode, double *H, double *B) {
    int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n || j < i)
        return;
    if (i == j) {
        atomicAdd(H + i * n + i, i == *root ? 1.e4 : (valid[i] ? 1.e-10 : 1.));
        return;
    }
    if (!valid[i] || !valid[j])
        return;
    auto &e = edges[pairid(i, j, n)];
    double wt = weight(e);
    if (wt <= 0)
        return;
    V y = logarithm(mul(inv(rot[j]), mul(e.r, rot[i])));
    double sq = dot(y, y);
    wt /= 1 + sq / (sigma * sigma);
    if (mode) {
        V dir = mv(inv(rot[j]), e.t) * (-1.);
        double scale = fmin(1.5, fmax(.002, e.depth));
        y = dir * scale;
        if (mode == 2) {
            V d = c[j] - c[i];
            y = dir * fmax(dot(d, dir), .35 * scale);
            wt /= sqrt(dot(d - y, d - y) + .0004);
        }
    }
    H[i * n + j] = -wt;
    atomicAdd(H + i * n + i, wt);
    atomicAdd(H + j * n + j, wt);
    atomicAdd(B + i, -wt * y.x);
    atomicAdd(B + j, wt * y.x);
    atomicAdd(B + i + n, -wt * y.y);
    atomicAdd(B + j + n, wt * y.y);
    atomicAdd(B + i + 2 * n, -wt * y.z);
    atomicAdd(B + j + 2 * n, wt * y.z);
}
__global__ void update(int n, R *r, V *c, const double *B, int mode, int *valid, const int *info) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    V delta = {B[i], B[n + i], B[2 * n + i]};
    if (info[0] || info[1] || !isfinite(dot(delta, delta))) {
        valid[i] = 0;
        return;
    }
    if (mode)
        c[i] = delta;
    else
        r[i] = mul(r[i], exponential(delta));
}
__global__ void finish(int n, const R *r, const V *c, const int *valid, Pose *out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n)
        return;
    V t = mv(r[i], c[i]) * (-1.);
    for (int k = 0; k < 9; k++)
        out[i].a[k + k / 3] = valid[i] ? r[i].d[k] : NAN;
    out[i].a[3] = t.x;
    out[i].a[7] = t.y;
    out[i].a[11] = t.z;
}
__global__ void gate(int n, const R *r, const Edge *e, const int *valid, unsigned char *mask,
                     const int *cuts) {
    int i = blockIdx.y, j = blockIdx.x;
    if (j <= i)
        return;
    int k = pairid(i, j, n);
    if (cuts[k] == cuts[k + 1])
        return;
    if (valid[i] && valid[j] && weight(e[k]) > 0) {
        V v = logarithm(mul(inv(r[j]), mul(e[k].r, r[i])));
        if (dot(v, v) < .01)
            return;
    }
    for (int p = cuts[k] + threadIdx.x; p < cuts[k + 1]; p += blockDim.x)
        mask[p] = 0;
}
std::mutex mutex;
cusolverDnHandle_t solver = nullptr;
// Per-call storage, including when captured into a CUDA graph. A failed
// allocation or solve cannot leave device pointers in the next invocation.
struct Workspace {
    cudaStream_t stream;
    unsigned char *mem = nullptr;
    ~Workspace() {
        if (mem)
            cudaFreeAsync(mem, stream);
    }
};
} // namespace
#define GPU(call)                                                                                          \
    do {                                                                                                   \
        auto err = (call);                                                                                 \
        if (int(err))                                                                                      \
            return int(err);                                                                               \
    } while (0)
extern "C" int global_pose(int n, const void *edges_, const int *cuts, unsigned char *mask, void *out_,
                           void *stream) {
    auto edges = static_cast<const Edge *>(edges_);
    auto out = static_cast<Pose *>(out_);
    if (n < 3 || n > 1024)
        return -1;
    auto st = static_cast<cudaStream_t>(stream);
    std::lock_guard<std::mutex> hold(mutex);
    if (!solver)
        GPU(cusolverDnCreate(&solver));
    GPU(cusolverDnSetStream(solver, st));
    int space = 0;
    GPU(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, n, nullptr, n, &space));
    Workspace arena{st};
    size_t size = 0;
    auto reserve = [&](size_t bytes) {
        size_t offset = size;
        size += (bytes + 255) & ~size_t(255);
        return offset;
    };
    size_t rot = reserve(n * sizeof(R)), centres = reserve(n * sizeof(V));
    size_t rhs = reserve(3 * n * sizeof(double)), matrix = reserve(n * n * sizeof(double));
    size_t flags = reserve((n + 3) * sizeof(int)), work = reserve(std::max(1, space) * sizeof(double));
    GPU(cudaMallocAsync(&arena.mem, size, st));
    auto r = reinterpret_cast<R *>(arena.mem + rot);
    auto c = reinterpret_cast<V *>(arena.mem + centres);
    auto b = reinterpret_cast<double *>(arena.mem + rhs);
    auto h = reinterpret_cast<double *>(arena.mem + matrix);
    auto valid = reinterpret_cast<int *>(arena.mem + flags);
    auto scratch = reinterpret_cast<double *>(arena.mem + work);
    int *anchor = valid + n, *info = anchor + 1;
    int block = 32;
    while (block < n)
        block *= 2;
    GPU(cudaMemsetAsync(r, 0, sizeof(R) * n, st));
    seed<<<1, block, 0, st>>>(n, edges, r, valid, anchor);
    double sigma[8] = {.18, .10, .06, .04, .03, .02, .015, .012};
    for (int step = 0; step < 15; step++) {
        int mode = step < 8 ? 0 : step == 8 ? 1 : 2;
        GPU(cudaMemsetAsync(h, 0, n * n * sizeof(double), st));
        GPU(cudaMemsetAsync(b, 0, n * 3 * sizeof(double), st));
        normal<<<dim3((n + 127) / 128, n), 128, 0, st>>>(n, edges, r, c, valid, anchor,
                                                         sigma[std::min(7, step)], mode, h, b);
        GPU(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, n, h, n, scratch, space, info));
        GPU(cusolverDnDpotrs(solver, CUBLAS_FILL_MODE_LOWER, n, 3, h, n, b, n, info + 1));
        update<<<(n + 127) / 128, 128, 0, st>>>(n, r, c, b, mode, valid, info);
    }
    finish<<<(n + 127) / 128, 128, 0, st>>>(n, r, c, valid, out);
    gate<<<dim3(n, n), 64, 0, st>>>(n, r, edges, valid, mask, cuts);
    GPU(cudaGetLastError());
    return 0;
}
