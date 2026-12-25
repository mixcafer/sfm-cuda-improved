// nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler=-fPIC -shared gpu_pnp.cu -o libgpu_pnp.so
// Calibrated P3P, preemptive RANSAC and joint 6-parameter pose refinement.
#include <cuda_runtime.h>
#include <cmath>

namespace {
#define D __device__ __forceinline__
constexpr int groups = 32, threads = 128;
struct V {
    double x, y, z;
};
struct Pose {
    double a[3][4];
};
struct Match {
    V X;
    float2 u;
    int cell;
    float weight;
};
struct Record {
    Pose p;
    int count, rank;
    double cost;
};
D V operator+(V a, V b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
D V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
D V operator*(V a, double b) {
    return {a.x * b, a.y * b, a.z * b};
}
D V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
D double dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
D double sq(V a) {
    return dot(a, a);
}
D V unit(V a) {
    return a * rsqrt(sq(a));
}
D V ray(float2 u, const double *k) {
    return unit({(u.x - k[2]) / k[0], (u.y - k[5]) / k[4], 1.});
}
D unsigned rng(unsigned &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}
D double eval(const double *r, V x) {
    return r[0] * x.x + r[1] * x.y + r[2] * x.z + r[3];
}
D bool better(int n, double e, int nb, double eb) {
    return n > nb || (n == nb && e < eb);
}
D bool better(const Record &a, const Record &b) {
    return a.rank != b.rank ? a.rank > b.rank : better(a.count, a.cost, b.count, b.cost);
}
using Mask = unsigned long long;
// Occupancy pyramid. Each cell votes once in the fine and coarse grids.
// A bounded support bonus breaks near ties in favor of more inliers.
D int spread_rank(Mask cells, int n) {
    Mask coarse = (cells | (cells >> 1));
    coarse = (coarse | (coarse >> 8)) & 0x0055005500550055ull;
    return 16 * __popcll(cells) + 32 * __popcll(coarse) + 128 * n / (128 + n);
}

template <bool spread>
__global__ void compact(int P, const float2 *xy, const int *ids, const V *X, Match *m, int *num,
                        const double *K) {
    int c = blockIdx.x;
    __shared__ int n, bins[64], offsets[8];
    if (spread && threadIdx.x < 64)
        bins[threadIdx.x] = 0;
    if (!threadIdx.x)
        n = 0;
    __syncthreads();
    // Preserve input keypoint order. Atomic slot assignment would change the
    // fixed-seed RANSAC samples with warp scheduling between repeated runs.
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int b = 0; b < P; b += blockDim.x) {
        int j = b + threadIdx.x, i = c * P + j, k = j < P ? ids[i] : -1;
        V p = k >= 0 ? X[k] : V{};
        float2 u = k >= 0 ? xy[i] : float2{};
        bool keep = k >= 0 && isfinite(sq(p)) && isfinite(u.x) && isfinite(u.y);
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (!lane)
            offsets[warp] = __popc(mask);
        __syncthreads();
        if (!threadIdx.x) {
#pragma unroll
            for (int w = 0; w < 8; w++) {
                int cnt = offsets[w];
                offsets[w] = n;
                n += cnt;
            }
        }
        __syncthreads();
        int cell = 0;
        if (spread && keep) {
            // Half-width/height inferred from principal point for the working image.
            int x = min(7, max(0, int(4. * u.x / fmax(1., K[2]))));
            int y = min(7, max(0, int(4. * u.y / fmax(1., K[5]))));
            cell = x + 8 * y;
            atomicAdd(&bins[cell], 1);
        }
        if (keep)
            m[c * P + offsets[warp] + __popc(mask & ((1u << lane) - 1))] = {p, u, cell, 1.f};
        __syncthreads();
    }
    __syncthreads();
    if (!threadIdx.x)
        num[c] = n;
    if (spread)
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            auto &a = m[c * P + j];
            a.weight = fminf(1.f, 4.f / bins[a.cell]);
        }
}

// Solve the Grunert ratio quartic on t = distance_1/(distance_0 + distance_1).
// Split the unit interval into monotone segments at the derivative's real roots.
D double poly(double a, double b, double c, double d, double e, double x) {
    return (((a * x + b) * x + c) * x + d) * x + e;
}
D int critical(double a, double b, double c, double d, double *t) {
    int n = 0;
    if (fabs(a) < 1.e-12 * (fabs(b) + fabs(c) + fabs(d))) {
        if (fabs(b) < 1.e-14) {
            if (c != 0)
                t[n++] = -d / c;
        } else if (c * c >= 4 * b * d) {
            double v = sqrt(c * c - 4 * b * d);
            t[n++] = (-c - v) / (2 * b);
            t[n++] = (-c + v) / (2 * b);
        }
    } else if (a != 0.) {
        double h = b / (3 * a), p = c / (3 * a) - h * h, q = h * h * h - .5 * h * c / a + .5 * d / a;
        double disc = q * q + p * p * p;
        if (disc >= 0.) {
            double u = cbrt(-q - copysign(sqrt(disc), q));
            t[n++] = (u == 0. ? 0. : u - p / u) - h;
        } else {
            double r = sqrt(-p), theta = acos(fmax(-1., fmin(1., -q / (r * r * r)))) / 3.;
            t[n++] = 2 * r * cos(theta + 2.09439510239319549) - h;
            t[n++] = 2 * r * cos(theta - 2.09439510239319549) - h;
            t[n++] = 2 * r * cos(theta) - h;
        }
    }
    if (n == 2 && t[0] > t[1]) {
        double a = t[0];
        t[0] = t[1];
        t[1] = a;
    }
    return n;
}
D Pose align(V p, V a, V b, V x, V y, V z) {
    V A = unit(a - p), C = unit(cross(A, b - p)), B = cross(C, A);
    V U = unit(y - x), W = unit(cross(U, z - x)), L = cross(W, U);
    Pose out;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        V r = A * U.x + B * L.x + C * W.x;
        out.a[j][0] = r.x;
        out.a[j][1] = r.y;
        out.a[j][2] = r.z;
        out.a[j][3] = x.x - dot(p, r);
        U = {U.y, U.z, U.x};
        L = {L.y, L.z, L.x};
        W = {W.y, W.z, W.x};
        x = {x.y, x.z, x.x};
    }
    return out;
}
template <bool spread> D void score(Record &a, const Match *m, int n, const double *K, double tol) {
    a.count = 0;
    a.cost = 0.;
    Mask cells = 0;
    for (int i = 0; i < min(n, 96); i++) {
        Match v = m[n > 96 ? ((32 * i + int(blockIdx.x)) * n) / (32 * 96) : i];
        double z = eval(a.p.a[2], v.X);
        double x = K[0] * eval(a.p.a[0], v.X) + (K[2] - v.u.x) * z;
        double y = K[4] * eval(a.p.a[1], v.X) + (K[5] - v.u.y) * z;
        double e = x * x + y * y;
        if (z > 1.e-8 && e < tol * tol * z * z) {
            a.count++;
            a.cost += e / (z * z);
            if (spread)
                cells |= 1ull << v.cell;
        }
    }
    a.rank = spread ? spread_rank(cells, a.count) : a.count;
}
template <bool spread>
D void sample(const Match *m, int n, const double *K, double tol, unsigned seed, Record &best) {
    int i = __umulhi(rng(seed), n), j = __umulhi(rng(seed), n - 1), k = __umulhi(rng(seed), n - 2);
    j += j >= i;
    k += k >= min(i, j);
    k += k >= max(i, j);
    // Mix uniform sampling with trials favoring sparse, distinct cells.
    if (spread && (threadIdx.x & 3)) {
#pragma unroll
        for (int draw = 0; draw < 4; draw++) {
            int a = __umulhi(rng(seed), n), b = __umulhi(rng(seed), n), d = __umulhi(rng(seed), n);
            if (a != j && a != k && m[a].weight > m[i].weight)
                i = a;
            if (m[b].cell != m[i].cell && b != k && (m[j].cell == m[i].cell || m[b].weight > m[j].weight))
                j = b;
            if (m[d].cell != m[i].cell && m[d].cell != m[j].cell &&
                (m[k].cell == m[i].cell || m[k].cell == m[j].cell || m[d].weight > m[k].weight))
                k = d;
        }
    }
    V P = m[i].X, Q = m[j].X, R = m[k].X;
    V f = ray(m[i].u, K), g = ray(m[j].u, K), h = ray(m[k].u, K);
    double l = sq(Q - P), a = sq(Q - R), b = sq(P - R);
    if (!(sq(cross(Q - P, R - P)) > 1.e-10 * l * b))
        return;
    double p = dot(f, g), q = dot(f, h), r = dot(g, h);
    // Homogeneous depth ratios (1-t,t,y). S = distance(P,Q)^2 in ratio space.
    // y=N/D from subtracting squared PR,QR equations. (N-q*(1-t)*D)^2
    // plus ((1-q^2)*(1-t)^2 - b*S)*D^2 gives the final quartic.
    a /= l;
    b /= l;
    double s = 2 * (1 + p), u = a - b, d0 = 2 * q, d1 = -2 * (q + r);
    double h0 = 1 + u - q * d0, h1 = -2 - u * s - q * (d1 - d0), h2 = u * s + q * d1;
    double g0 = 1 - q * q - b, g1 = -2 * (1 - q * q) + b * s, g2 = 1 - q * q - b * s;
    double A = h2 * h2 + g2 * d1 * d1, B = 2 * h1 * h2 + g1 * d1 * d1 + 2 * g2 * d1 * d0;
    double C = h1 * h1 + 2 * h0 * h2 + g0 * d1 * d1 + 2 * g1 * d1 * d0 + g2 * d0 * d0;
    double Dd = 2 * h0 * h1 + g1 * d0 * d0 + 2 * g0 * d1 * d0, E = h0 * h0 + g0 * d0 * d0;
    double t[4];
    int roots = critical(4 * A, 3 * B, 2 * C, Dd, t);
    t[roots] = 1.;
    double left = 0, fl = E;
    for (int it = 0; it <= roots; it++) {
        double right = t[it];
        if (right <= 0 || right > 1)
            continue;
        double fr = poly(A, B, C, Dd, E, right);
        if ((fl < 0) != (fr < 0)) {
            double lo = left, hi = right;
#pragma unroll 4
            for (int j = 0; j < 36; j++) {
                double mid = .5 * (lo + hi);
                if ((poly(A, B, C, Dd, E, mid) < 0) == (fl < 0))
                    lo = mid;
                else
                    hi = mid;
            }
            double x = .5 * (lo + hi), w = 1. - x, S = 1. - s * x * w;
            double y = (1. - 2 * x + u * S) / (d0 + d1 * x);
            if (y > 0 && S > 0) {
                double v = sqrt(l / S);
                Record cand;
                cand.p = align(P, Q, R, f * (w * v), g * (x * v), h * (y * v));
                score<spread>(cand, m, n, K, tol);
                if (better(cand, best))
                    best = cand;
            }
        }
        left = right;
        fl = fr;
    }
}
template <bool spread>
__global__ void hypotheses(int P, const Match *m, const int *num, const double *K, const Pose *input,
                           Record *out, double tol) {
    int c = blockIdx.y, id = blockIdx.x, l = threadIdx.x, n = num[c];
    if (n < 4)
        return;
    m += c * P;
    Record local{};
    if (id < groups) {
        unsigned seed = 0x9e3779b9u * (1 + l + threads * (id + groups * c));
        sample<spread>(m, n, K, tol, seed, local);
        __shared__ double merit[threads];
        __shared__ int index[threads];
        merit[l] = local.rank - local.cost / (tol * tol * 128.);
        index[l] = l;
        __syncthreads();
        for (int k = threads / 2; k; k >>= 1) {
            if (l < k && merit[l + k] > merit[l]) {
                merit[l] = merit[l + k];
                index[l] = index[l + k];
            }
            __syncthreads();
        }
        if (index[0] != l)
            return;
    } else {
        if (l)
            return;
        local.p = input[c];
    }
    out[c * (groups + 1) + id] = local;
}

D double sum(double x) {
#pragma unroll
    for (int h = 16; h; h >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, h);
    return x;
}
// Solve a diagonally damped 6x6 normal equation, then apply left rotation.
__device__ void step(Pose &a, double H[6][7]) {
    double v[6];
#pragma unroll
    for (int i = 0; i < 6; i++)
        H[i][i] = H[i][i] * 1.000001 + 1.e-9;
#pragma unroll
    for (int i = 0; i < 6; i++) {
        double inv = 1. / H[i][i];
#pragma unroll
        for (int j = i + 1; j < 6; j++) {
            double f = H[j][i] * inv;
#pragma unroll
            for (int k = i + 1; k < 7; k++)
                H[j][k] -= f * H[i][k];
        }
    }
#pragma unroll
    for (int i = 5; i >= 0; i--) {
        double b = H[i][6];
#pragma unroll
        for (int j = i + 1; j < 6; j++)
            b -= H[i][j] * v[j];
        v[i] = b / H[i][i];
    }
    V w{v[3], v[4], v[5]};
    double theta = sqrt(sq(w));
    double A = theta < 1.e-7 ? 1. : sin(theta) / theta,
           B = theta < 1.e-7 ? .5 : (1. - cos(theta)) / (theta * theta);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        V p{a.a[0][i], a.a[1][i], a.a[2][i]};
        V q = cross(w, p);
        V y = p + q * A + cross(w, q) * B;
        a.a[0][i] = y.x;
        a.a[1][i] = y.y;
        a.a[2][i] = y.z;
    }
    for (int i = 0; i < 3; i++)
        a.a[i][3] += v[i];
}
template <bool spread>
__global__ void polish(int P, const Match *m, const int *num, const double *K, Record *out, double tol) {
    int c = blockIdx.y, id = c * (groups + 1) + blockIdx.x, n = num[c], l = threadIdx.x;
    if (n < 4)
        return;
    m += c * P;
    __shared__ Pose a;
    __shared__ double buf[threads / 32][29];
    __shared__ int stop;
    __shared__ Mask coverage;
    if (l == 0) {
        a = out[id].p;
        stop = 0;
    }
    Record best{};
    for (int it = 0; it <= 7; it++) {
        if (spread && !l)
            coverage = 0;
        __syncthreads();
        if (stop)
            break;
        int count = 0;
        double cost = 0., values[27] = {};
        double limit = tol * tol * (it < 2 ? 4. : 1.);
        for (int j = l; j < n; j += threads) {
            Match v = m[j];
            double z = eval(a.a[2], v.X);
            if (!(z > 1.e-8))
                continue;
            double iz = 1. / z, x = eval(a.a[0], v.X) * iz, y = eval(a.a[1], v.X) * iz;
            double fx = K[0], fy = K[4];
            double u = v.u.x - (K[2] + fx * x), w = v.u.y - (K[5] + fy * y);
            double e = u * u + w * w;
            if (!(e < limit))
                continue;
            if (e < tol * tol) {
                count++;
                cost += e;
                if (spread)
                    atomicOr(&coverage, 1ull << v.cell);
            }
            double weight = e < .25 * tol * tol ? 1. : .5 * tol * rsqrt(e);
            if (spread)
                weight *= v.weight;
            double du[6] = {fx * iz, 0., -fx * iz * x, -fx * x * y, fx * (1. + x * x), -fx * y};
            double dv[6] = {0., fy * iz, -fy * iz * y, -fy * (1. + y * y), fy * x * y, fy * x};
#pragma unroll
            for (int i = 0; i < 6; i++) {
                double s = du[i] * weight, t = dv[i] * weight;
#pragma unroll
                for (int k = 0; k <= i; k++)
                    values[i * (i + 1) / 2 + k] += s * du[k] + t * dv[k];
                values[21 + i] += s * u + t * w;
            }
        }
#pragma unroll
        for (int i = 0; i < 29; i++) {
            double d = sum(i == 27 ? double(count) : i == 28 ? cost : values[i]);
            if (!(l & 31))
                buf[l / 32][i] = d;
        }
        __syncthreads();
        if (l < 29) {
            double s = 0;
#pragma unroll
            for (int j = 0; j < threads / 32; j++)
                s += buf[j][l];
            buf[0][l] = s;
        }
        __syncthreads();
        if (!l) {
            count = int(buf[0][27]);
            cost = buf[0][28];
            int rank = spread ? spread_rank(coverage, count) : count;
            if (count < min(n, 6))
                rank = 0;
            Record trial = {a, count, rank, cost};
            if (!it || better(trial, best))
                best = trial;
            if (count < 3 || it == 7)
                stop = 1;
            else {
                double H[6][7];
#pragma unroll
                for (int i = 0; i < 6; i++) {
#pragma unroll
                    for (int j = 0; j <= i; j++)
                        H[i][j] = H[j][i] = buf[0][i * (i + 1) / 2 + j];
                    H[i][6] = buf[0][21 + i];
                }
                step(a, H);
            }
        }
    }
    if (!l)
        out[id] = best;
}
__global__ void choose(Record *out, Pose *poses, const int *num, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n)
        return;
    if (num[c] < 4)
        return;
    out += c * (groups + 1);
    Record best = out[groups];
    for (int i = 0; i < groups; i++)
        if (better(out[i], best))
            best = out[i];
    if (best.count >= min(6, num[c]))
        poses[c] = best.p;
}
} // namespace

template <bool spread>
static int run_pnp(int n, int P, const float *xy, const int *pid, const double *X, const double *K,
                   double *poses, float tol, void *stream) {
    if (n < 1 || n > 65535 || P < 4 || !(tol > 0))
        return -1;
    cudaStream_t st = (cudaStream_t)stream;
    Match *m;
    size_t total =
        size_t(n) * P * sizeof(Match) + size_t(n) * (groups + 1) * sizeof(Record) + n * sizeof(int);
    auto e = cudaMallocAsync(&m, total, st);
    if (e)
        return int(e);
    Record *out = (Record *)(m + size_t(n) * P);
    int *num = (int *)(out + size_t(n) * (groups + 1));
    compact<spread><<<n, 256, 0, st>>>(P, (const float2 *)xy, pid, (const V *)X, m, num, K);
    dim3 grid(groups + 1, n);
    hypotheses<spread><<<grid, threads, 0, st>>>(P, m, num, K, (Pose *)poses, out, tol);
    polish<spread><<<grid, threads, 0, st>>>(P, m, num, K, out, tol);
    choose<<<(n + 63) / 64, 64, 0, st>>>(out, (Pose *)poses, num, n);
    e = cudaFreeAsync(m, st);
    return int(e == cudaSuccess ? cudaGetLastError() : e);
}

extern "C" int gpu_pnp(int n, int P, const float *xy, const int *pid, const double *X, const double *K,
                       double *poses, float tol, void *stream) {
    return run_pnp<false>(n, P, xy, pid, X, K, poses, tol, stream);
}
extern "C" int gpu_pnp_spread(int n, int P, const float *xy, const int *pid, const double *X,
                              const double *K, double *poses, float tol, void *stream) {
    return run_pnp<true>(n, P, xy, pid, X, K, poses, tol, stream);
}
