// CUDA-only quality-ordered conflict-free track linking and robust triangulation.
// nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler=-fPIC -shared gpu_tracks.cu -o libgpu_tracks.so
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <climits>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace {
using U64 = unsigned long long;
using Byte = unsigned char;
struct Edge {
    int a, b;
    U64 rank;
};
struct Node {
    int parent, next;
    U64 mask;
}; // root parent = -length
struct Vec {
    double x, y, z;
};
struct Camera {
    Vec c, r[3];
    bool valid;
};
struct Match {
    float i, j, a, b, quality;
};
struct UV {
    float x, y;
};
struct Obs {
    double cam, id, x, y;
};
struct Candidate {
    Vec pt;
    double cost;
    int num;
};
struct Work {
    Candidate *hyp;
    Node *nodes;
    U64 *bits;
    int words;
    U64 *best;
    Edge *edges[2];
    int *length; // edge counts [0,1], short tracks, members, long tracks
    int *active, *members;
    Vec *rays, *points;
    U64 *output;
    Camera *cams;
};
#define D __device__ __forceinline__
D Vec operator+(Vec a, Vec b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
D Vec operator-(Vec a, Vec b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
D Vec operator*(Vec a, double t) {
    return {a.x * t, a.y * t, a.z * t};
}
D double dot(Vec a, Vec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
D double sq(Vec a) {
    return dot(a, a);
}
D Vec unit(Vec a) {
    return a * rsqrt(sq(a));
}
D bool finite(Vec a) {
    return isfinite(a.x) && isfinite(a.y) && isfinite(a.z);
}
D bool good(float a, int n) {
    return a >= 0 && a < n && int(a) == a;
}
D int tid() {
    return blockDim.x * blockIdx.x + threadIdx.x;
}

__global__ void prepare_cameras(int n, const double *poses, Camera *cams) {
    int i = tid();
    if (i >= n)
        return;
    const auto *p = poses + 12 * i;
    Camera a{};
    for (int k = 0; k < 3; k++)
        a.r[k] = {p[4 * k], p[4 * k + 1], p[4 * k + 2]};
    a.c = a.r[0] * (-p[3]) + a.r[1] * (-p[7]) + a.r[2] * (-p[11]);
    a.valid = finite(a.c) && finite(a.r[0]) && finite(a.r[1]) && finite(a.r[2]);
    cams[i] = a;
}
__global__ void prepare_nodes(int np, int P, const UV *xy, const double *K, Work s) {
    int a = tid();
    if (a >= np)
        return;
    int i = a / P;
    s.nodes[a] = {-1, a, 1ull << (i & 63)};
    if (s.words)
        for (int k = 0; k < s.words; ++k)
            s.bits[a * s.words + k] = (k == (i >> 6)) ? (1ull << (i & 63)) : 0ull;
    s.best[a] = s.output[a] = 0;
    const Camera &c = s.cams[i];
    UV v = xy[a];
    Vec d = {0, 0, 0};
    if (c.valid && v.x >= 0 && v.y >= 0 && isfinite(v.x) && isfinite(v.y))
        d = unit(c.r[0] * ((v.x - K[2]) / K[0]) + c.r[1] * ((v.y - K[5]) / K[4]) + c.r[2]);
    s.rays[a] = d;
}
D int root(const Node *s, int a) {
    int b;
    while ((b = s[a].parent) >= 0)
        a = b;
    return a;
}
D void submit(Work s, Edge e, int out) {
    // At most one reservation per warp.
    unsigned mask = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    int loc = 0;
    if (lane == leader)
        loc = atomicAdd(s.length + out, __popc(mask));
    loc = __shfl_sync(mask, loc, leader) + __popc(mask & ((1u << lane) - 1));
    s.edges[out][loc] = e;
    atomicMax(s.best + e.a, e.rank);
    atomicMax(s.best + e.b, e.rank);
}
__global__ void first(int n, int p, int m, const Match *matches, const Byte *keep, Work s) {
    int i = tid();
    if (i >= m || !keep[i])
        return;
    const auto e = matches[i];
    if (!(good(e.i, n) && good(e.j, n) && good(e.a, p) && good(e.b, p) && isfinite(e.quality)) ||
        e.i == e.j)
        return;
    int a = int(e.i) * p + int(e.a), b = int(e.j) * p + int(e.b);
    if (!(sq(s.rays[a]) > .5 && sq(s.rays[b]) > .5))
        return;
    unsigned bits = __float_as_uint(e.quality == 0 ? 0.f : e.quality);
    bits ^= (bits >> 31) ? 0xffffffffu : 0x80000000u;
    // Higher quality first, then smaller original index, even after compaction.
    submit(s, {a, b, (U64(bits) << 32) | (~unsigned(i))}, 0);
}
D bool conflict(const Node *s, int a, int b, int p) {
    if (!(s[a].mask & s[b].mask))
        return false;
    int j = b;
    do {
        int camera = j / p;
        if (s[a].mask & (1ull << (camera & 63))) {
            int i = a;
            do {
                if (i / p == camera)
                    return true;
                i = s[i].next;
            } while (i != a);
        }
        j = s[j].next;
    } while (j != b);
    return false;
}
D bool collide(Work w, int a, int b, int p) {
    if (!(w.nodes[a].mask & w.nodes[b].mask))
        return false;
    if (!w.words)
        return conflict(w.nodes, a, b, p);
    U64 hits = 0;
    for (int i = 0; i < w.words; ++i)
        hits |= w.bits[a * w.words + i] & w.bits[b * w.words + i];
    return hits != 0;
}
D void merge(Work w, int a, int b, int p) {
    Node *s = w.nodes;
    if (s[a].parent > s[b].parent) {
        int c = b;
        b = a;
        a = c;
    }
    // Proposal already ruled out conflicts.
    for (int i = 0; i < w.words; ++i)
        w.bits[a * w.words + i] |= w.bits[b * w.words + i];
    s[a].mask |= s[b].mask;
    s[a].parent += s[b].parent;
    s[b].parent = a;
    int c = s[a].next;
    s[a].next = s[b].next;
    s[b].next = c;
}
// Edges chosen by both roots are a matching. They can be committed in
// parallel without locks, and every commit preserves unique camera IDs.
__global__ void commit(Work s, int in, int p) {
    int n = s.length[in];
    for (int i = tid(); i < n; i += gridDim.x * blockDim.x) {
        Edge e = s.edges[in][i];
        if (s.best[e.a] == e.rank && s.best[e.b] == e.rank) {
            merge(s, e.a, e.b, p);
            s.edges[in][i].rank = 0;
        }
    }
}
__global__ void propose(Work s, int in, int p) {
    int n = s.length[in];
    for (int i = tid(); i < n; i += gridDim.x * blockDim.x) {
        Edge e = s.edges[in][i];
        if (!e.rank)
            continue;
        int a = root(s.nodes, e.a), b = root(s.nodes, e.b);
        if (a != b && !collide(s, a, b, p))
            submit(s, {a, b, e.rank}, in ^ 1);
    }
}
// Finish exceptionally long priority chains on-device, with no host count read.
__global__ void finish(Work s, int in, int p) {
    int n = s.length[in];
    Edge *edges = s.edges[in];
    while (n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            Edge e = edges[i];
            if (s.best[e.a] == e.rank && s.best[e.b] == e.rank) {
                merge(s, e.a, e.b, p);
                edges[i].rank = 0;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            Edge e = edges[i];
            atomicExch(s.best + e.a, 0ull);
            atomicExch(s.best + e.b, 0ull);
        }
        __syncthreads();
        if (threadIdx.x == 0)
            s.length[in ^ 1] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            Edge e = edges[i];
            if (!e.rank)
                continue;
            int a = root(s.nodes, e.a), b = root(s.nodes, e.b);
            if (a != b && !collide(s, a, b, p))
                submit(s, {a, b, e.rank}, in ^ 1);
        }
        __syncthreads();
        in ^= 1;
        edges = s.edges[in];
        n = s.length[in];
    }
}
D bool midpoint(Vec a, Vec u, Vec b, Vec v, Vec &x) {
    double c = dot(u, v), s = 1 - c * c;
    if (!(s > 1.e-12))
        return false;
    Vec d = b - a;
    double f = dot(d, u), g = dot(d, v);
    double l = (f - c * g) / s, r = (c * f - g) / s;
    if (!(l > 0 && r > 0))
        return false;
    x = (a + b + u * l + v * r) * .5;
    return finite(x);
}
struct Track {
    int first, p;
    const UV *xy;
    const double *K;
    Work s;
    double tol2;
    int count;
    D int key(int i) const { return s.members[i]; }
    D Vec center(int i) const { return s.cams[key(i) / p].c; }
    D int next(int i) const { return i + 1 == first + count ? first : i + 1; }
    D double error(int i, Vec x) const {
        const Camera &a = s.cams[key(i) / p];
        Vec d = x - a.c;
        double z = dot(a.r[2], d);
        if (!(z > 1.e-10))
            return 1.e150;
        double iz = 1. / z;
        double u = (K[2] - xy[key(i)].x) + K[0] * dot(a.r[0], d) * iz;
        double v = (K[5] - xy[key(i)].y) + K[4] * dot(a.r[1], d) * iz;
        return u * u + v * v;
    }
    D int farthest(int seed) const {
        int i = first, chosen = seed;
        double best = -1;
        Vec d = s.rays[key(seed)];
        do {
            double score = sq(d - s.rays[key(i)]);
            if (score > best)
                best = score, chosen = i;
        } while ((i = next(i)) != first);
        return chosen;
    }
    D bool trial(Vec x, Vec &best, int &num, double &cost) const {
        int n = 0, i = first;
        double curr = 0;
        do {
            double e = error(i, x);
            if (e <= tol2)
                n++, curr += e;
        } while ((i = next(i)) != first);
        if (n > num || (n == num && curr < cost)) {
            best = x;
            num = n;
            cost = curr;
            return true;
        }
        return false;
    }
    D void pair(int a, int b, Vec &best, int &num, double &cost) const {
        Vec x;
        if (midpoint(center(a), s.rays[key(a)], center(b), s.rays[key(b)], x))
            trial(x, best, num, cost);
    }
    D bool refine(Vec &best, int &num, double &cost) const {
        // Refit by minimizing pixel errors with an explicit symmetric 3x3 solve.
        double xx = 0, xy1 = 0, xz = 0, yy = 0, yz = 0, zz = 0;
        Vec g = {};
        int i = first;
        do {
            const Camera &a = s.cams[key(i) / p];
            Vec d = best - a.c;
            double z = dot(a.r[2], d);
            if (z <= 1.e-10)
                continue;
            double iz = 1. / z, h = dot(a.r[0], d) * iz, k = dot(a.r[1], d) * iz;
            double u = xy[key(i)].x - K[2] - K[0] * h, v = xy[key(i)].y - K[5] - K[4] * k;
            if (u * u + v * v > tol2)
                continue;
            Vec r = (a.r[0] - a.r[2] * h) * (K[0] * iz);
            Vec t = (a.r[1] - a.r[2] * k) * (K[4] * iz);
            xx += r.x * r.x + t.x * t.x;
            xy1 += r.x * r.y + t.x * t.y;
            xz += r.x * r.z + t.x * t.z;
            yy += r.y * r.y + t.y * t.y;
            yz += r.y * r.z + t.y * t.z;
            zz += r.z * r.z + t.z * t.z;
            g = g + r * u + t * v;
        } while ((i = next(i)) != first);
        Vec m = {yy * zz - yz * yz, xz * yz - xy1 * zz, xy1 * yz - xz * yy};
        Vec l = {m.y, xx * zz - xz * xz, xz * xy1 - xx * yz};
        Vec q = {m.z, l.z, xx * yy - xy1 * xy1};
        double det = xx * m.x + xy1 * m.y + xz * m.z, trace = xx + yy + zz;
        if (!(det > 1.e-15 * trace * trace * trace))
            return false;
        Vec step = {dot(m, g) / det, dot(l, g) / det, dot(q, g) / det};
        if (!finite(step) || sq(step) < 1.e-26)
            return false;
        return trial(best + step, best, num, cost);
    }
    D bool baseline(Vec x) const {
        // Reject triangulations supported only by rays within one degree
        // of parallel or antiparallel. Use the fitted point, not image noise.
        int i = first;
        do {
            if (error(i, x) > tol2)
                continue;
            Vec a = x - center(i);
            int j = next(i);
            while (j != first) {
                Vec b = x - center(j);
                double d = dot(a, b);
                if (d * d < .9996954135095479 * sq(a) * sq(b) && error(j, x) <= tol2)
                    return true;
                j = next(j);
            }
        } while ((i = next(i)) != first);
        return false;
    }
};
D int sample_index(unsigned &x, int n) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return __umulhi(x, unsigned(n));
}
__global__ void candidates(int np, int need, Work s) {
    int i = tid();
    if (i >= np || s.nodes[i].parent > -need)
        return;
    int n = -s.nodes[i].parent;
    int begin = atomicAdd(s.length + 3, n);
    s.best[i] = begin; // reuse the vote array after all merges
    int slot = n > 8 ? np - 1 - atomicAdd(s.length + 4, 1) : atomicAdd(s.length + 2, 1);
    s.active[slot] = i;
    // Compact once so all random-access robust hypotheses and repeated
    // reprojection passes over this track can read members contiguously.
    for (int j = 0, id = i; j < n; ++j, id = s.nodes[id].next)
        s.members[begin + j] = id;
}
__global__ void triangulate(int np, Work s, int p, const UV *xy, const double *K, double tol2, int need) {
    int index = tid();
    if (index >= s.length[2] + s.length[4])
        return;
    int f = s.active[index < s.length[4] ? np - 1 - index : index - s.length[4]], n = -s.nodes[f].parent;
    int begin = int(s.best[f]);
    Track q{begin, p, xy, K, s, tol2, n};
    Vec best = {};
    int num;
    double cost;
    if (index < s.length[4]) {
        const auto h = s.hyp[index];
        best = h.pt;
        cost = h.cost;
        num = h.num;
    } else {
        num = 0;
        cost = 1.e150;
        int b = q.farthest(begin), a = q.farthest(b);
        q.pair(a, b, best, num, cost);
        if (num < n) {
            for (int i = begin + 1; i < begin + n && num < n; i++)
                for (int j = begin; j != i && num < n; j++)
                    if (!((i == a && j == b) || (j == a && i == b)))
                        q.pair(i, j, best, num, cost);
        }
    }
    if (num < need)
        return;
#pragma unroll 1
    for (int i = 0; i < 3; i++)
        if (!q.refine(best, num, cost))
            break;
    if (!q.baseline(best))
        return;
    s.points[f] = best;
    s.output[f] = (1ull << 32) + unsigned(num);
}

// Score up to 32 hypotheses concurrently for each long track.
__global__ void long_tracks(int np, Work s, int p, const UV *xy, const double *K, double tol2) {
    int warp = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (warp >= s.length[4])
        return;
    int index = np - 1 - warp;
    int f = s.active[index], n = -s.nodes[f].parent;
    int begin = int(s.best[f]);
    Track q{begin, p, xy, K, s, tol2, n};
    Vec best = {};
    int num = 0;
    double cost = 1.e150;
    int b = q.farthest(begin), a = q.farthest(b);
    q.pair(a, b, best, num, cost);
    if (num < n) {
        unsigned rng = unsigned(f) + 117717;
        int r, t;
        for (int k = 0; k <= lane; ++k) {
            r = sample_index(rng, n);
            t = sample_index(rng, n - 1);
        }
        t += t >= r;
        q.pair(begin + r, begin + t, best, num, cost);
        constexpr unsigned full = ~0u;
        // Preserve sequential stopping: first perfect pair, or stop after
        // >=8 trials once support reaches 80%. Tie-break by trial index.
        unsigned perfect = __ballot_sync(full, num == n);
        unsigned good = __ballot_sync(full, num * 5 >= n * 4);
        int stop = good ? max(7, __ffs(good) - 1) : 31;
        if (perfect)
            stop = min(stop, __ffs(perfect) - 1);
        int most = lane <= stop ? num : 0;
#if __CUDA_ARCH__ >= 800
        most = __reduce_max_sync(full, most);
#else
        for (int k = 16; k > 0; k >>= 1)
            most = max(most, __shfl_xor_sync(full, most, k));
#endif
        double min_cost = (num == most && lane <= stop) ? cost : 1.e200;
        for (int k = 16; k > 0; k >>= 1)
            min_cost = fmin(min_cost, __shfl_xor_sync(full, min_cost, k));
        int win = __ffs(__ballot_sync(full, lane <= stop && num == most && cost == min_cost)) - 1;
        best.x = __shfl_sync(full, best.x, win);
        best.y = __shfl_sync(full, best.y, win);
        best.z = __shfl_sync(full, best.z, win);
        num = most;
        cost = min_cost;
    }
    if (!lane)
        s.hyp[warp] = {best, cost, num};
}
__global__ void scatter(int np, int p, const UV *xy, const double *K, double tol2, Work s, Vec *points,
                        Obs *obs, int *count, int *ids) {
    int f = tid();
    if (f >= np)
        return;
    U64 end = s.output[f], prev = f ? s.output[f - 1] : 0ull;
    if (f == np - 1) {
        count[0] = int(end >> 32);
        count[1] = int(end);
    }
    if (end == prev)
        return;
    int j = int(prev), id = int(prev >> 32);
    Vec pt = s.points[f];
    points[id] = pt;
    int begin = int(s.best[f]), n = -s.nodes[f].parent;
    Track q{begin, p, xy, K, s, tol2, n};
    for (int t = begin; t < begin + n; t++) {
        if (q.error(t, pt) <= tol2) {
            int i = q.key(t);
            if (ids)
                ids[j] = i % p;
            obs[j++] = {double(i / p), double(id), double(xy[i].x), double(xy[i].y)};
        }
    }
}
struct Scratch {
    void *ptr = nullptr;
    cudaStream_t stream;
    ~Scratch() {
        if (ptr)
            cudaFreeAsync(ptr, stream);
    }
};
} // namespace
extern "C" int gpu_tracks_with_ids(int n, int P, int M, const float *xy, const float *matches,
                                   const Byte *inlier, const double *poses, const double *K, double *X,
                                   double *obs, int *counts, float tol, int min_views, int *ids,
                                   void *stream) {
    if (n < 1 || P < 1 || M < 0 || int64_t(n) * P >= INT_MAX - 256 || !(tol > 0) || !std::isfinite(tol) ||
        min_views < 2 || !counts || !poses || !xy || !K || !X || !obs || (M && (!matches || !inlier)))
        return int(cudaErrorInvalidValue);
    const int np = n * P;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!M || n < min_views)
        return int(cudaMemsetAsync(counts, 0, 8, st));
    const int threads = 256, blocks = (np + 255) / 256;
    const int em = int((size_t(M) + 255) / 256);
    size_t scratch = 0;
#define CK(call)                                                                                           \
    do {                                                                                                   \
        auto err = (call);                                                                                 \
        if (err != cudaSuccess)                                                                            \
            return int(err);                                                                               \
    } while (0)
    CK(cub::DeviceScan::InclusiveSum(nullptr, scratch, (U64 *)nullptr, (U64 *)nullptr, np, st));
    size_t bytes = 0;
    Scratch arena{nullptr, st};
    Work s{};
    for (int pass = 0; pass < 2; pass++) {
        bytes = 0;
        auto alloc = [&](size_t amount) {
            Byte *pos = arena.ptr ? static_cast<Byte *>(arena.ptr) + bytes : nullptr;
            bytes += (amount + 255) & ~size_t(255);
            return pos;
        };
        s.nodes = (Node *)alloc(sizeof(Node) * np);
        s.hyp = (Candidate *)alloc(sizeof(Candidate) * (np / 9));
        s.words = (n <= 1024 && np < INT_MAX / 16) ? (n + 63) / 64 : 0;
        s.bits = (U64 *)alloc(sizeof(U64) * np * s.words);
        s.cams = (Camera *)alloc(sizeof(Camera) * n);
        s.rays = (Vec *)alloc(sizeof(Vec) * np);
        s.points = (Vec *)alloc(sizeof(Vec) * np);
        s.active = (int *)alloc(sizeof(int) * np);
        s.length = (int *)alloc(sizeof(int) * 5);
        s.members = (int *)alloc(sizeof(int) * np);
        s.best = (U64 *)alloc(sizeof(U64) * np);
        s.output = (U64 *)alloc(sizeof(U64) * np);
        for (int k = 0; k < 2; k++)
            s.edges[k] = (Edge *)alloc(sizeof(Edge) * M);
        if (!pass)
            CK(cudaMallocAsync(&arena.ptr, bytes + scratch, st));
    }
    CK(cudaMemsetAsync(s.length, 0, 5 * sizeof(int), st));
    prepare_cameras<<<(n + 255) / 256, threads, 0, st>>>(n, poses, s.cams);
    prepare_nodes<<<blocks, threads, 0, st>>>(np, P, (const UV *)xy, K, s);
    first<<<em, threads, 0, st>>>(n, P, M, (const Match *)matches, inlier, s);
    int in = 0;
    for (int r = 0; r < 40; ++r) {
        int cap = std::min(em, r < 5 ? 1536 : (r < 12 ? 256 : 48));
        commit<<<cap, threads, 0, st>>>(s, in, P);
        CK(cudaMemsetAsync(s.length + (in ^ 1), 0, sizeof(int), st));
        CK(cudaMemsetAsync(s.best, 0, sizeof(U64) * np, st));
        propose<<<cap, threads, 0, st>>>(s, in, P);
        in ^= 1;
    }
    finish<<<1, threads, 0, st>>>(s, in, P);
    candidates<<<blocks, threads, 0, st>>>(np, min_views, s);
    double t2 = double(tol) * tol;
    if (np >= 9)
        long_tracks<<<(np / 9 + 3) / 4, 128, 0, st>>>(np, s, P, (const UV *)xy, K, t2);
    triangulate<<<(np / min_views + 127) / 128, 128, 0, st>>>(np, s, P, (const UV *)xy, K, t2, min_views);
    CK(cub::DeviceScan::InclusiveSum(static_cast<Byte *>(arena.ptr) + bytes, scratch, s.output, s.output,
                                     np, st));
    scatter<<<blocks, threads, 0, st>>>(np, P, (const UV *)xy, K, t2, s, (Vec *)X, (Obs *)obs, counts, ids);
    return int(cudaGetLastError());
}
extern "C" int gpu_tracks(int n, int P, int M, const float *xy, const float *matches, const Byte *inlier,
                          const double *poses, const double *K, double *X, double *obs, int *counts,
                          float tol, int min_views, void *stream) {
    return gpu_tracks_with_ids(n, P, M, xy, matches, inlier, poses, K, X, obs, counts, tol, min_views,
                               nullptr, stream);
}
