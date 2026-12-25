// Full calibrated bundle adjustment. All arrays are double, contiguous, on device.
// nvcc -std=c++17 -arch=sm_120 -O3 -Xcompiler=-fPIC -shared gpu_ba.cu -lcusolver -lcublas -o libgpu_ba.so
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>

namespace gpu_joint {
constexpr int block = 256;
struct Pose {
    double r[3][4];
};
struct Point {
    double p[3];
};
struct Obs {
    double c, p, u, v;
};
struct Normal {
    double d[6], b[3];
}; // packed lower triangular (00,10,11,20,21,22)
struct Cross {
    double e[6][3];
};
struct State {
    double lambda, old_cost, new_cost;
    int accepted, info;
};
struct View {
    int n, m, l, d;
    double delta;
    Pose *P, *trialP;
    Point *X, *trialX;
    const Obs *obs;
    const double *K;
    Normal *points;
    Cross *W;
    double *S, *b;
    int *head, *next;
    State *s;
    const int *counts;
    __device__ inline int points_count() const { return counts ? min(m, counts[0]) : m; }
    __device__ inline int obs_count() const { return counts ? min(l, counts[1]) : l; }
};
__device__ __forceinline__ double eval(const double *a, const Point &p) {
    return a[0] * p.p[0] + a[1] * p.p[1] + a[2] * p.p[2] + a[3];
}
__device__ __forceinline__ bool valid(const Obs &o, View v) {
    return o.c >= 0. && o.c < v.n && o.p >= 0. && o.p < v.points_count() && o.c == int(o.c) &&
           o.p == int(o.p) && isfinite(o.u) && isfinite(o.v);
}
__global__ void adjacency(View v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
        *v.s = State{1.e-4, 0., 0., 0, 0};
    if (i < v.obs_count()) {
        auto o = v.obs[i];
        if (valid(o, v))
            v.next[i] = atomicExch(v.head + int(o.p), i);
    }
}
__global__ void objective(View v, bool trial) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double cost = 0;
    if (i < v.obs_count()) {
        Obs o = v.obs[i];
        if (valid(o, v)) {
            const auto &a = (trial ? v.trialP : v.P)[int(o.c)];
            Point p = (trial ? v.trialX : v.X)[int(o.p)];
            double z = eval(a.r[2], p);
            if (z > 1.e-8) {
                double x = eval(a.r[0], p) * v.K[0] / z + v.K[2] - o.u;
                double y = eval(a.r[1], p) * v.K[4] / z + v.K[5] - o.v;
                double r = x * x + y * y;
                cost = r <= v.delta * v.delta ? r : v.delta * (2. * sqrt(r) - v.delta);
            } else
                cost = isfinite(z) ? 2000. * v.delta : 1.e200;
        }
    }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1)
        cost += __shfl_down_sync(0xffffffff, cost, k);
    if (!(threadIdx.x & 31))
        atomicAdd(trial ? &v.s->new_cost : &v.s->old_cost, cost);
}

// Left camera increments (dt,domega), point increments in world coordinates.
// Each observation contributes a 2x6 camera and a 2x3 point Jacobian, and a
// retained 6x3 coupling block for exact elimination/back-substitution.
__global__ void linearize(View v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
        v.s->new_cost = 0;
    if (i >= v.obs_count())
        return;
    Obs o = v.obs[i];
    if (!valid(o, v))
        return;
    int cam = int(o.c), point = int(o.p);
    const auto &a = v.P[cam];
    Point p = v.X[point];
    double z = eval(a.r[2], p);
    if (!(z > 1.e-8)) {
        v.W[i] = Cross{};
        return;
    }
    double iz = 1. / z, fx = v.K[0], fy = v.K[4];
    double x = eval(a.r[0], p) * iz, y = eval(a.r[1], p) * iz;
    double u = o.u - (v.K[2] + fx * x), w = o.v - (v.K[5] + fy * y);
    double d2 = u * u + w * w;
    double weight = (d2 > v.delta * v.delta ? v.delta * rsqrt(d2) : 1.);
    double jx[3], jy[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        jx[j] = fx * iz * (a.r[0][j] - x * a.r[2][j]);
        jy[j] = fy * iz * (a.r[1][j] - y * a.r[2][j]);
    }
    Normal &q = v.points[point];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        double r = weight * jx[j], s = weight * jy[j];
        atomicAdd(q.b + j, r * u + s * w);
#pragma unroll
        for (int k = 0; k <= j; k++)
            atomicAdd(q.d + j * (j + 1) / 2 + k, r * jx[k] + s * jy[k]);
    }
    if (cam == 0) {
        v.W[i] = Cross{};
        return;
    }
    double du[6] = {fx * iz, 0., -fx * iz * x, -fx * x * y, fx * (1. + x * x), -fx * y};
    double dv[6] = {0., fy * iz, -fy * iz * y, -fy * (1. + y * y), fy * x * y, fy * x};
    int base = 6 * (cam - 1);
#pragma unroll
    for (int j = 0; j < 6; j++) {
        double r = du[j] * weight, s = dv[j] * weight;
        atomicAdd(v.b + base + j, r * u + s * w);
#pragma unroll
        for (int k = 0; k <= j; k++)
            atomicAdd(v.S + (base + k) * v.d + base + j, r * du[k] + s * dv[k]);
#pragma unroll
        for (int k = 0; k < 3; k++)
            v.W[i].e[j][k] = r * jx[k] + s * jy[k];
    }
}
__global__ void invert_points(View v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v.points_count())
        return;
    double *p = v.points[i].d;
    double lm = v.s->lambda, pad = lm * 1.e-6 + 1.e-12;
    double a = p[0] * (1. + lm) + pad, b = p[1], c = p[2] * (1. + lm) + pad;
    double d = p[3], e = p[4], f = p[5] * (1. + lm) + pad;
    double u = c * f - e * e, h = d * e - b * f, w = b * e - c * d;
    double inv = 1. / (a * u + b * h + d * w);
    p[0] = u * inv;
    p[1] = h * inv;
    p[2] = (a * f - d * d) * inv;
    p[3] = w * inv;
    p[4] = (b * d - a * e) * inv;
    p[5] = (a * c - b * b) * inv;
}
__device__ __forceinline__ Point multiply(const double *D, const double *r) {
    return Point{{D[0] * r[0] + D[1] * r[1] + D[3] * r[2], D[1] * r[0] + D[2] * r[1] + D[4] * r[2],
                  D[3] * r[0] + D[4] * r[1] + D[5] * r[2]}};
}
__device__ __forceinline__ double dot(Point q, const double *w) {
    return q.p[0] * w[0] + q.p[1] * w[1] + q.p[2] * w[2];
}
// One warp per observation. Compute upper camera block entries transposed
// into cuSOLVER's lower, column-major storage. The diagonal is symmetric.
__global__ void eliminate(View v) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= v.obs_count())
        return;
    Obs o = v.obs[i];
    if (!valid(o, v) || o.c < 1)
        return;
    int t = int(o.p), cam = int(o.c);
    int lane = threadIdx.x & 31, a = lane / 6, b = lane % 6;
    auto &D = v.points[t];
    Point q = multiply(D.d, v.W[i].e[a]);
    Point extra = multiply(D.d, v.W[i].e[5]);
    int col = 6 * (cam - 1) + a;
    if (b == 0)
        atomicAdd(v.b + col, -dot(q, D.b));
    for (int l = v.head[t]; l != -1; l = v.next[l]) {
        int j = int(v.obs[l].c);
        if (j < cam)
            continue;
        int row = 6 * (j - 1);
        atomicAdd(v.S + col * v.d + row + b, -dot(q, v.W[l].e[b]));
        if (lane < 4)
            atomicAdd(v.S + (6 * (cam - 1) + 5) * v.d + row + 2 + lane, -dot(extra, v.W[l].e[2 + lane]));
    }
}
__global__ void damp(View v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < v.d) {
        double &x = v.S[i * (v.d + 1)];
        x += v.s->lambda * (fabs(x) + 1.e-5) + 1.e-9;
    }
}
__global__ void move_poses(View v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v.n)
        return;
    Pose a = v.P[i];
    if (i) {
        const auto *d = v.b + 6 * (i - 1);
        double x = d[3], y = d[4], z = d[5], angle2 = x * x + y * y + z * z;
        double angle = sqrt(angle2);
        double A = angle2 < 1.e-12 ? 1. - angle2 / 6. : sin(angle) / angle;
        double B = angle2 < 1.e-12 ? .5 - angle2 / 24. : (1. - cos(angle)) / angle2;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            double u = a.r[0][k], w = a.r[1][k], q = a.r[2][k];
            double dx = y * q - z * w, dy = z * u - x * q, dz = x * w - y * u;
            a.r[0][k] += A * dx + B * (y * dz - z * dy);
            a.r[1][k] += A * dy + B * (z * dx - x * dz);
            a.r[2][k] += A * dz + B * (x * dy - y * dx);
        }
#pragma unroll
        for (int k = 0; k < 3; k++)
            a.r[k][3] += d[k];
    }
    v.trialP[i] = a;
}
__global__ void move_points(View v) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= v.points_count())
        return;
    Normal D = v.points[t];
    for (int l = v.head[t]; l != -1; l = v.next[l]) {
        int i = int(v.obs[l].c);
        if (!i)
            continue;
#pragma unroll
        for (int a = 0; a < 6; a++) {
            double step = v.b[6 * (i - 1) + a];
#pragma unroll
            for (int j = 0; j < 3; j++)
                D.b[j] -= step * v.W[l].e[a][j];
        }
    }
    auto q = multiply(D.d, D.b);
#pragma unroll
    for (int j = 0; j < 3; j++)
        q.p[j] += v.X[t].p[j];
    v.trialX[t] = q;
}
__global__ void decide(State *s) {
    bool good = s->info == 0 && isfinite(s->new_cost) && s->new_cost < s->old_cost;
    s->accepted = good;
    if (good) {
        s->old_cost = s->new_cost;
        s->lambda = fmax(1.e-9, s->lambda * .28);
    } else
        s->lambda = fmin(1.e8, s->lambda * 8.);
}
__global__ void commit(View v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!v.s->accepted)
        return;
    if (i < v.n)
        v.P[i] = v.trialP[i];
    if (i < v.points_count())
        v.X[i] = v.trialX[i];
}

struct Solver {
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    ~Solver() {
        if (blas)
            cublasDestroy(blas);
        if (solver)
            cusolverDnDestroy(solver);
    }
};
static thread_local Solver handles;
} // namespace gpu_joint
#define GPU_CHECK(x)                                                                                       \
    do {                                                                                                   \
        int err = int(x);                                                                                  \
        if (err)                                                                                           \
            return err;                                                                                    \
    } while (0)
#define SOLVER_CHECK(x)                                                                                    \
    do {                                                                                                   \
        int err = int(x);                                                                                  \
        if (err)                                                                                           \
            return 1000 + err;                                                                             \
    } while (0)
#define BLAS_CHECK(x)                                                                                      \
    do {                                                                                                   \
        int err = int(x);                                                                                  \
        if (err)                                                                                           \
            return 2000 + err;                                                                             \
    } while (0)
extern "C" int gpu_ba_counts(int nc, int np, int no, double *poses, double *X, const double *obs,
                             const double *K, int iters, float huber, const int *counts, void *stream) {
    using namespace gpu_joint;
    if (nc < 2 || nc > 7000 || np <= 0 || no <= 0 || no > 60000000 || !(huber > 0) || iters < 0)
        return -1;
    if (!iters)
        return 0;
    auto st = static_cast<cudaStream_t>(stream);
    auto &h = handles;
    if (!h.solver)
        SOLVER_CHECK(cusolverDnCreate(&h.solver));
    if (!h.blas)
        BLAS_CHECK(cublasCreate(&h.blas));
    SOLVER_CHECK(cusolverDnSetStream(h.solver, st));
    BLAS_CHECK(cublasSetStream(h.blas, st));
    const int D = 6 * (nc - 1);
    int work = 0;
    SOLVER_CHECK(cusolverDnDpotrf_bufferSize(h.solver, CUBLAS_FILL_MODE_LOWER, D, nullptr, D, &work));
    View v{nc, np, no, D, huber, (Pose *)poses, nullptr, (Point *)X, nullptr, (const Obs *)obs, K};
    v.counts = counts;
    // Stream-ordered scratch, including graph capture. No device-to-host reads.
    size_t cur = 0;
    auto reserve = [&](size_t bytes) {
        size_t off = cur;
        cur += (bytes + 255) & ~size_t(255);
        return off;
    };
    size_t op = reserve(nc * sizeof(Pose)), ox = reserve(np * sizeof(Point));
    size_t os = reserve(sizeof(State)), ow = reserve(no * sizeof(Cross)), on = reserve(np * sizeof(Normal));
    size_t oh = reserve(np * sizeof(int)), ol = reserve(no * sizeof(int));
    size_t om = reserve(size_t(D) * D * sizeof(double)), ob = reserve(D * sizeof(double)),
           ou = reserve(size_t(work) * sizeof(double));
    unsigned char *mem = nullptr;
    GPU_CHECK(cudaMallocAsync(&mem, cur, st));
    v.trialP = (Pose *)(mem + op);
    v.trialX = (Point *)(mem + ox);
    v.s = (State *)(mem + os);
    v.W = (Cross *)(mem + ow);
    v.points = (Normal *)(mem + on);
    v.head = (int *)(mem + oh);
    v.next = (int *)(mem + ol);
    v.S = (double *)(mem + om);
    v.b = (double *)(mem + ob);
    int gs = (no + block - 1) / block, gm = (np + block - 1) / block, gc = (nc + block - 1) / block;
    GPU_CHECK(cudaMemsetAsync(v.head, -1, np * sizeof(int), st));
    adjacency<<<gs, block, 0, st>>>(v);
    objective<<<gs, block, 0, st>>>(v, false);
    for (int it = 0; it < iters; it++) {
        GPU_CHECK(cudaMemsetAsync(v.points, 0, np * sizeof(Normal), st));
        GPU_CHECK(cudaMemsetAsync(v.S, 0, ob - om + D * sizeof(double), st));
        linearize<<<gs, block, 0, st>>>(v);
        invert_points<<<gm, block, 0, st>>>(v);
        eliminate<<<(no + 7) / 8, block, 0, st>>>(v);
        damp<<<(D + block - 1) / block, block, 0, st>>>(v);
        SOLVER_CHECK(cusolverDnDpotrf(h.solver, CUBLAS_FILL_MODE_LOWER, D, v.S, D, (double *)(mem + ou),
                                      work, &v.s->info));
        const double one = 1.;
        for (auto op : {CUBLAS_OP_N, CUBLAS_OP_T})
            BLAS_CHECK(cublasDtrsm(h.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, op,
                                   CUBLAS_DIAG_NON_UNIT, D, 1, &one, v.S, D, v.b, D));
        move_poses<<<gc, block, 0, st>>>(v);
        move_points<<<gm, block, 0, st>>>(v);
        objective<<<gs, block, 0, st>>>(v, true);
        decide<<<1, 1, 0, st>>>(v.s);
        const int commit_blocks = (gm > gc ? gm : gc);
        commit<<<commit_blocks, block, 0, st>>>(v);
    }
    GPU_CHECK(cudaFreeAsync(mem, st));
    return int(cudaGetLastError());
}

extern "C" int gpu_ba(int nc, int np, int no, double *poses, double *X, const double *obs, const double *K,
                      int iters, float huber, void *stream) {
    return gpu_ba_counts(nc, np, no, poses, X, obs, K, iters, huber, nullptr, stream);
}
