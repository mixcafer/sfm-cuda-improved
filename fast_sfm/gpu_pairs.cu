// nvcc -std=c++17 -arch=sm_120 -O3 --use_fast_math -Xcompiler=-fPIC -shared gpu_pairs.cu -o libgpu_pairs.so
// Calibrated essential matrix fitting for contiguous groups of matches.
// One CTA per edge, one robust pose fit per warp. No host counts or staging.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
namespace {
using V = float3;
constexpr int THREADS = 256, WARPS = THREADS / 32;
constexpr unsigned FULL = 0xffffffff;
struct R3 {
    V a, b, c;
};
struct Pose {
    R3 R;
    V t;
};
__device__ __forceinline__ V operator+(V a, V b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ __forceinline__ V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ __forceinline__ V operator*(float v, V a) {
    return {v * a.x, v * a.y, v * a.z};
}
__device__ __forceinline__ float dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ V unit(V a) {
    return rsqrtf(fmaxf(1.e-30f, dot(a, a))) * a;
}
__device__ __forceinline__ V mul(R3 a, V b) {
    return {dot(a.a, b), dot(a.b, b), dot(a.c, b)};
}
__device__ __forceinline__ V tmul(R3 a, V b) {
    return b.x * a.a + b.y * a.b + b.z * a.c;
}
__device__ __forceinline__ V xray(float4 p) {
    return V{p.x, p.y, 1};
}
__device__ __forceinline__ V yray(float4 p) {
    return V{p.z, p.w, 1};
}
__device__ __forceinline__ float sqxy(V a) {
    return a.x * a.x + a.y * a.y;
}
__device__ __forceinline__ unsigned rng(unsigned &seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
__device__ __forceinline__ float sum(float v) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        v += __shfl_xor_sync(FULL, v, i);
    return v;
}
__device__ __forceinline__ V broadcast(V a, int lane) {
    return {__shfl_sync(FULL, a.x, lane), __shfl_sync(FULL, a.y, lane), __shfl_sync(FULL, a.z, lane)};
}
__device__ __forceinline__ V orth(V a) {
    return unit(fabsf(a.x) < .8f ? V{0, -a.z, a.y} : V{a.y, -a.x, 0});
}

__device__ R3 rotate(R3 a, V w) {
    float q = dot(w, w), f = 1.f - q * (1.f / 6.f - q / 120.f), g = .5f - q * (1.f / 24.f - q / 720.f);
    V u = w.y * a.c - w.z * a.b, v = w.z * a.a - w.x * a.c, k = w.x * a.b - w.y * a.a;
    return {a.a + f * u + g * (w.y * k - w.z * v), a.b + f * v + g * (w.z * u - w.x * k),
            a.c + f * k + g * (w.x * v - w.y * u)};
}
__device__ R3 ortho(R3 M) {
    V a = unit(M.a), c = unit(cross(a, M.b));
    return {a, cross(c, a), c};
}

__device__ float4 fetch(const float *xy, const float *m, int P, float4 k) {
    auto a = reinterpret_cast<const float2 *>(xy)[int(m[0]) * P + int(m[2])];
    auto b = reinterpret_cast<const float2 *>(xy)[int(m[1]) * P + int(m[3])];
    return {(a.x - k.z) * k.x, (a.y - k.w) * k.y, (b.x - k.z) * k.x, (b.y - k.w) * k.y};
}

// Each eight-lane group solves a calibrated 8x9 homogeneous linear system
// with a column pivot chosen from the remaining coordinates.
__device__ R3 eight(float4 p) {
    float r[9] = {p.z * p.x, p.z * p.y, p.z, p.w * p.x, p.w * p.y, p.w, p.x, p.y, 1};
    int lane = threadIdx.x & 7;
    unsigned used = 0;
    int own = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float pivot = 0;
        int col = 0;
#pragma unroll
        for (int a = 0; a < 9; ++a) {
            if (!(used & (1u << a)) && fabsf(r[a]) > fabsf(pivot))
                pivot = r[a], col = a;
        }
        col = __shfl_sync(FULL, col, j, 8);
        used |= 1u << col;
        if (j == lane)
            own = col;
        float f = 0.f;
#pragma unroll
        for (int a = 0; a < 9; ++a)
            if (a == col)
                f = r[a];
        float scale = __shfl_sync(FULL, f, j, 8);
        scale = fabsf(scale) > 1.e-9f ? 1.f / scale : 0.f;
#pragma unroll
        for (int a = 0; a < 9; ++a) {
            float row = __shfl_sync(FULL, r[a], j, 8) * scale;
            r[a] = lane == j ? row : r[a] - f * row;
        }
    }
    float coef = 0;
#pragma unroll
    for (int a = 0; a < 9; ++a)
        if (!(used & (1u << a)))
            coef = -r[a];
    float e[9];
#pragma unroll
    for (int a = 0; a < 9; ++a)
        e[a] = float(!(used & (1u << a)));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = __shfl_sync(FULL, own, j, 8);
        float x = __shfl_sync(FULL, coef, j, 8);
#pragma unroll
        for (int a = 0; a < 9; ++a)
            if (a == c)
                e[a] = x;
    }
    return {{e[0], e[1], e[2]}, {e[3], e[4], e[5]}, {e[6], e[7], e[8]}};
}

__device__ float evaluate(R3 E, float4 p, float th) {
    V a = mul(E, xray(p)), b = tmul(E, yray(p));
    float d = dot(a, yray(p));
    return fmaxf(0.f, 1.f - d * d / (th * (sqxy(a) + sqxy(b)) + 1e-18f));
}

// Rank-two decomposition. The translation is the left null vector,
// and the two rotation alternatives derive from a polar orthonormalization
// of the first two rows in the frame perpendicular to that vector.
__device__ Pose decompose(R3 E, const float4 *pairs, int num) {
    V a = {E.a.x, E.b.x, E.c.x}, b = {E.a.y, E.b.y, E.c.y}, c = {E.a.z, E.b.z, E.c.z};
    V t = cross(a, b), q = cross(b, c), r = cross(c, a);
    if (dot(q, q) > dot(t, t))
        t = q;
    if (dot(r, r) > dot(t, t))
        t = r;
    t = unit(t);
    V u = orth(t), v = cross(t, u);
    V h = tmul(E, v), g = -1.f * tmul(E, u);
    V d = unit(cross(h, g));
    V first = unit(h + cross(g, d));
    V second = cross(d, first);
    R3 R = {u.x * first + v.x * second, u.y * first + v.y * second, u.z * first + v.z * second};
    float a0 = 0, b0 = 0;
    for (int i = threadIdx.x & 31; i < num; i += 32) {
        V x = xray(pairs[i]), y = yray(pairs[i]);
        V p = mul(R, x), w = dot(d, x) * t;
        float xt = dot(d, x), yt = dot(t, y);
        float v0 = dot(y, p), v1 = xt * yt;
        float r0 = dot(x, x) * yt, r1 = dot(y, y) * xt;
        a0 += float((r0 - (v1 + v0) * xt) * ((v1 + v0) * yt - r1) > 0);
        b0 += float((r0 - (v1 - v0) * xt) * ((v1 - v0) * yt - r1) > 0);
    }
    float dir = sum(a0) >= sum(b0) ? 1.f : -1.f;
    return {{dir * R.a + t.x * d, dir * R.b + t.y * d, dir * R.c + t.z * d}, t};
}

__device__ Pose generate(const float4 *p, const float *prior, int count, float sigma, int warp,
                         unsigned seed) {
    int lane = threadIdx.x & 31;
    if (warp >= 5) {
        // Far-depth start. Rotation from normalized rays provides alternative
        // seeds for low-parallax pairs where linear E is poorly conditioned.
        V q = {0, 0, 0};
        float w = 0;
        for (int j = lane; j < count; j += 32) {
            V a = unit(xray(p[j])), b = unit(yray(p[j]));
            q = q + prior[j] * cross(a, b);
            w += prior[j];
        }
        V omega = 1.f / fmaxf(1e-8f, sum(w)) * V{sum(q.x), sum(q.y), sum(q.z)};
        return {rotate({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, omega), warp == 5   ? V{1, 0, 0}
                                                                  : warp == 6 ? V{0, 1, 0}
                                                                              : V{0, 0, 1}};
    }
    int chosen = 0;
    float peak = -1;
    R3 winner{};
#pragma unroll 1
    for (int trial = 0; trial < 3; trial++) {
        int id = rng(seed) % count;
        if (trial < 2) {
            int k = rng(seed) % count;
            if (prior[k] > prior[id])
                id = k;
        }
        R3 E = eight(p[id]);
        float qual = 0;
        for (int j = lane % 8; j < count; j += 8)
            qual += evaluate(E, p[j], 9 * sigma * sigma);
        for (int k = 4; k; k >>= 1)
            qual += __shfl_xor_sync(FULL, qual, k, 8);
        if (qual > peak)
            peak = qual, winner = E;
    }
    float score = -1.f;
    for (int j = 0; j < 32; j += 8) {
        float f = __shfl_sync(FULL, peak, j);
        if (f > score)
            score = f, chosen = j;
    }
    R3 selected = {broadcast(winner.a, chosen), broadcast(winner.b, chosen), broadcast(winner.c, chosen)};
    return decompose(selected, p, count);
}

__device__ void solve5(float *h, float *dx, int n) {
    float L[5][5];
#pragma unroll
    for (int i = 0; i < 5; i++) {
#pragma unroll
        for (int j = 0; j <= i; j++) {
            float a = h[i * (i + 1) / 2 + j];
#pragma unroll
            for (int k = 0; k < j; k++)
                a -= L[i][k] * L[j][k];
            L[i][j] = (i == j) ? rsqrtf(fmaxf(1e-7f * n, a + 1e-7f * n)) : a * L[j][j];
        }
        float b = -h[15 + i];
#pragma unroll
        for (int j = 0; j < i; j++)
            b -= dx[j] * L[i][j];
        dx[i] = b * L[i][i];
    }
#pragma unroll
    for (int i = 4; i >= 0; i--) {
        float b = dx[i];
#pragma unroll
        for (int j = i + 1; j < 5; j++)
            b -= dx[j] * L[j][i];
        dx[i] = b * L[i][i];
    }
}

// Five unknowns: a left SO(3) increment and a two-vector in the tangent
// plane to S^2. The Jacobian is analytic; the denominator and robust
// Cauchy weights are recomputed before every Gauss-Newton step.
__device__ Pose refine(Pose a, const float4 *p, int n, float sigma, int steps) {
    int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int it = 0; it < steps; it++) {
        float scale = steps < 8 ? .9f : fmaxf(.8f, 9.f * __expf(-.5f * it));
        float rr = scale * sigma;
        rr *= rr;
        V t = a.t, u = orth(t), v = cross(t, u);
        float h[20] = {};
        for (int i = lane; i < n; i += 32) {
            V x = mul(a.R, xray(p[i])), y = yray(p[i]);
            V l = cross(t, x), m = tmul(a.R, cross(y, t));
            float e = dot(y, l);
            float w = 1.f / (sqxy(l) + sqxy(m) + e * e / rr + 1e-12f);
            V ar = dot(t, x) * y - dot(x, y) * t;
            V tr = cross(x, y);
            float J[5] = {ar.x, ar.y, ar.z, dot(tr, u), dot(tr, v)};
#pragma unroll
            for (int k = 0; k < 5; k++) {
                float s = J[k] * w;
#pragma unroll
                for (int b = 0; b <= k; ++b)
                    h[k * (k + 1) / 2 + b] += s * J[b];
                h[15 + k] += s * e;
            }
        }
#pragma unroll
        for (int k = 0; k < 20; k++)
            h[k] = sum(h[k]);
        float dx[5];
        solve5(h, dx, n);
        V w = {dx[0], dx[1], dx[2]}, d = dx[3] * u + dx[4] * v;
        float f = fminf(1.f, .32f * rsqrtf(fmaxf(dot(w, w), dot(d, d)) + 1e-20f));
        a.R = rotate(a.R, f * w);
        a.t = unit(t + f * d);
    }
    a.R = ortho(a.R);
    return a;
}

// Return signed inverse depth only when both depths have equal sign and
// are less than 200 baseline units. A negative sign votes to flip t.
__device__ float depth(const Pose &a, float4 p, float sigma, float &weight) {
    V x = mul(a.R, xray(p)), y = yray(p), t = a.t;
    V e = cross(t, x), f = tmul(a.R, cross(y, t));
    float v = dot(e, y), ss = sqxy(e) + sqxy(f);
    if (!(v * v < ss * sigma * sigma))
        return 0.f;
    V c = cross(x, y);
    float d = dot(c, c), u = dot(c, cross(y, t)), b = dot(c, cross(x, t));
    // d0=(xy*yt-yy*xt), d1=(xx*yt-xy*xt)
    if (!(u * b > 0 && fabsf(u) < 200 * d && fabsf(b) < 200 * d))
        return 0.f;
    weight = 1.f - .65f * v * v / (ss * sigma * sigma);
    return d / u;
}

__device__ int blocksum(int x, int *tmp) {
    int t = threadIdx.x;
    for (int j = 16; j; j >>= 1)
        x += __shfl_down_sync(FULL, x, j);
    if (!(t & 31))
        tmp[t / 32] = x;
    __syncthreads();
    int v = 0;
#pragma unroll
    for (int i = 0; i < WARPS; i++)
        v += tmp[i];
    __syncthreads();
    return v;
}

__global__ void estimate(int P, const float *xy, const float *matches, const int *cuts, const double *K,
                         double *edges, unsigned char *mask) {
    int pair = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t & 31;
    int lo = cuts[pair], n = cuts[pair + 1] - lo;
    double *out = edges + 14 * pair;
    if (t < 14)
        out[t] = 0;
    if (n < 18 || n > P) {
        for (int j = t; j < n; j += THREADS)
            mask[lo + j] = 0;
        return;
    }
    __shared__ float4 p[THREADS];
    __shared__ float prior[THREADS];
    __shared__ Pose pool[WARPS];
    __shared__ float score[WARPS];
    __shared__ int tmp[WARPS];
    __shared__ int pick;
    int count = min(n, THREADS);
    float4 k = {1.f / float(K[0]), 1.f / float(K[4]), float(K[2]), float(K[5])};
    float sigma = (k.x + k.y) * .5f;
    if (t < count) {
        int index = lo + (t * n) / count;
        const float *m = matches + 5 * index;
        p[t] = fetch(xy, m, P, k);
        prior[t] = fmaxf(.05f, m[4]);
    }
    __syncthreads();
    unsigned seed = unsigned(pair * 1091 + t * 331 + 23) * 2654435761u;
    Pose a = {}, best = {};
    __shared__ float4 minimal[WARPS * 8];
    float best_score = -1;
    // Extra five-correspondence manifold hypotheses for small groups.
    // A rotating translation seed avoids a bias toward any camera axis.
    int trials = n < 160 ? 16 : 4;
#pragma unroll 1
    for (int round = 0; round < trials; round++) {
        if (round == 0) {
            a = generate(p, prior, count, sigma, warp, seed);
        } else {
            a = generate(p, prior, count, sigma, 5, seed);
            V random_t = V{float(int(rng(seed))) * 4.6566129e-10f, float(int(rng(seed))) * 4.6566129e-10f,
                           float(int(rng(seed))) * 4.6566129e-10f};
            a.t = unit(broadcast(random_t, 0));
            V axis = unit(broadcast(random_t, 1));
            a.R = rotate(a.R, (round % 3 == 0 ? .25f : round % 3 == 1 ? .10f : .04f) * axis);
            int idx = rng(seed) % count;
            int j = rng(seed) % count;
            if (prior[j] > prior[idx])
                idx = j;
            if (lane < 8)
                minimal[8 * warp + lane] = p[idx];
            __syncwarp();
            a = refine(a, minimal + 8 * warp, 5 + round % 3, sigma, 8);
            __syncwarp();
        }
        a = refine(a, p, count, sigma, 11);
        float qp = 0, qm = 0;
        for (int i = lane; i < count; i += 32) {
            float w = 0;
            float z = depth(a, p[i], 1.5f * sigma, w);
            if (z > 0)
                qp += w;
            if (z < 0)
                qm += w;
        }
        qp = sum(qp);
        qm = sum(qm);
        float win = fmaxf(qp, qm);
        if (win > best_score) {
            best_score = win;
            best = a;
            if (qm > qp)
                best.t = -1.f * a.t;
        }
    }
    if (!lane) {
        pool[warp] = best;
        score[warp] = best_score;
    }
    __syncthreads();
    if (!t) {
        int win = 0;
        for (int j = 1; j < WARPS; ++j)
            if (score[j] > score[win])
                win = j;
        pick = win;
    }
    __syncthreads();
    a = pool[pick];
    int voted = 0;
    extern __shared__ float invz[];
    for (int i = t; i < n; i += THREADS) {
        float w = 0;
        float z = depth(a, fetch(xy, matches + 5 * (lo + i), P, k), 1.5f * sigma, w);
        invz[i] = z > 0 ? z : 0.f;
        voted += z > 0;
    }
    int total = blocksum(voted, tmp);
    bool valid = total >= 18 && total >= .35f * n && dot(a.t, a.t) > .99f && dot(a.R.c, a.R.c) > .99f;
    for (int i = t; i < n; i += THREADS)
        mask[lo + i] = valid && invz[i] > 0;
    if (!valid)
        return;
    // Exact median order statistic over all positive inverse depths via
    // binary radix selection, with no host sample counts.
    unsigned prefix = 0;
    int rank = total / 2;
#pragma unroll 1
    for (int j = 30; j >= 0; j--) {
        unsigned now = prefix | (1u << j);
        int cnt = 0;
        for (int i = t; i < n; i += THREADS)
            cnt += __float_as_uint(invz[i]) >= now;
        int larger = blocksum(cnt, tmp);
        if (larger > rank)
            prefix = now;
    }
    if (!t) {
        float v[12] = {a.R.a.x, a.R.a.y, a.R.a.z, a.R.b.x, a.R.b.y, a.R.b.z,
                       a.R.c.x, a.R.c.y, a.R.c.z, a.t.x,   a.t.y,   a.t.z};
        for (int j = 0; j < 12; j++)
            out[j] = v[j];
        out[12] = __uint_as_float(prefix);
        out[13] = total;
    }
}
} // namespace
extern "C" int gpu_pairs(int n, int P, int L, const float *xy, const float *matches, const int *cuts,
                         const double *K, double *edges, unsigned char *inlier, void *stream) {
    if (n < 1 || P < 1 || P > 8192 || L < 0)
        return int(cudaErrorInvalidValue);
    if (!L)
        return 0;
    estimate<<<L, THREADS, P * sizeof(float), (cudaStream_t)stream>>>(P, xy, matches, cuts, K, edges,
                                                                      inlier);
    return int(cudaGetLastError());
}
