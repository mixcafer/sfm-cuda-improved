// Exhaustive mutual angular matching of quantized SIFT descriptors on CUDA.
#include <cuda_runtime.h>
#include <cub/device/device_select.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <cstdint>
#include <mutex>
#include <algorithm>
#include <cmath>
namespace {
using byte = unsigned char;

struct Best {
    int d, idx, second;
};
__device__ __forceinline__ void offer(Best &best, int d, int j) {
    bool win = d < best.d;
    best.second = min(best.second, max(d, best.d));
    best.idx = win ? j : best.idx;
    best.d = win ? d : best.d;
}

// Store 16 descriptors as four 32-byte K slices in MMA fragment order.
// One warp computes 16x16 products per tile without materializing scores.
__global__ void pack(const unsigned *src, uint4 *dst, int *norms, int count, int P, int Q) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x, lane = tid & 31;
    int base = tid / 32;
    if (base >= count * Q / 16)
        return;
    int row = base * 16 + (lane / 4), p = row % Q, n = row / Q;
    int sq0 = 0, sq1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int j = (n * P + p) * 32 + k * 8 + (lane & 3);
        unsigned a = p < P ? src[j] : 0, b = (p + 8) < P ? src[j + 8 * 32] : 0;
        unsigned c = p < P ? src[j + 4] : 0, d = (p + 8) < P ? src[j + 8 * 32 + 4] : 0;
        dst[(base * 4 + k) * 32 + lane] = make_uint4(a, b, c, d);
        sq0 = __dp4a(a, a, unsigned(sq0));
        sq0 = __dp4a(c, c, unsigned(sq0));
        sq1 = __dp4a(b, b, unsigned(sq1));
        sq1 = __dp4a(d, d, unsigned(sq1));
    }
    for (int j = 2; j; j >>= 1) {
        sq0 += __shfl_down_sync(~0u, sq0, j, 4);
        sq1 += __shfl_down_sync(~0u, sq1, j, 4);
    }
    if (!(lane & 3))
        norms[row] = sq0, norms[row + 8] = sq1;
}
__device__ __forceinline__ void product(uint4 a, unsigned b0, unsigned b1, int4 &d) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ void reduce_best(Best &x) {
#pragma unroll
    for (int d = 2; d; d >>= 1) {
        int s = __shfl_down_sync(~0u, x.d, d, 4), j = __shfl_down_sync(~0u, x.idx, d, 4);
        int t = __shfl_down_sync(~0u, x.second, d, 4);
        offer(x, s, j);
        x.second = min(x.second, t);
    }
}
__global__ void nearest(const uint4 *data, const int *norm, const int2 *pair, int L, int Q, Best *best,
                        const int *lengths) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 64 + (threadIdx.x / 32) * 16;
    if (row >= Q)
        return;
    int k = blockIdx.y;
    int2 id = pair[k % L];
    int A = k < L ? id.x : id.y, B = k < L ? id.y : id.x;
    if (row >= lengths[A]) {
        if (lane < 16)
            best[k * Q + row + lane] = {0, -1, 0};
        return;
    }
    int bound = lengths[B];
    int src = A * Q + row + lane / 4;
    int n0 = norm[src], n1 = norm[src + 8];
    uint4 a[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        a[t] = data[(A * Q + row) * 8 + t * 32 + lane];
    Best b0{1 << 28, -1, 1 << 28}, b1 = b0;
    for (int p = 0; p < bound; p += 16) {
        int4 d0 = {0, 0, 0, 0}, d1 = d0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint4 b = data[(B * Q + p) * 8 + t * 32 + lane];
            product(a[t], b.x, b.z, d0);
            product(a[t], b.y, b.w, d1);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int ix = p + (lane & 3) * 2 + 8 * j;
            int4 dots = j ? d1 : d0;
            offer(b0, -dots.x, ix);
            offer(b0, -dots.y, ix + 1);
            offer(b1, -dots.z, ix);
            offer(b1, -dots.w, ix + 1);
        }
    }
    reduce_best(b0);
    reduce_best(b1);
    if (!(lane & 3)) {
        if (!n0)
            b0.idx = -1;
        if (!n1)
            b1.idx = -1;
        int i = k * Q + row + lane / 4;
        best[i] = b0;
        best[i + 8] = b1;
    }
}
struct Match {
    float a, b, i, j, q;
};

template <class T> struct Buffer {
    T *p = nullptr;
    size_t n = 0;
    cudaError_t reserve(size_t size) {
        if (size <= n)
            return cudaSuccess;
        if (p)
            cudaFree(p);
        p = nullptr;
        n = 0;
        auto e = cudaMalloc(&p, size * sizeof(T));
        if (e == cudaSuccess)
            n = size;
        return e;
    }
};
std::mutex lock;
Buffer<int2> links;
Buffer<uint4> desc;
Buffer<int> norms, count, kept;
Buffer<byte> scratch;
Buffer<Best> best;
} // namespace

#define CHECK(expr)                                                                                        \
    do {                                                                                                   \
        auto e = (expr);                                                                                   \
        if (e != cudaSuccess)                                                                              \
            return int(e);                                                                                 \
    } while (0)

// COLMAP SiftGPU measures the angle between descriptors of nominal norm 512.
namespace {
Buffer<int> rows;
__device__ __forceinline__ float sift_angle(int negative_dot) {
    return acosf(fminf(1.f, -negative_dot * (1.f / 262144.f)));
}
struct AngularMatch {
    const Best *best;
    int L, P;
    float ratio, distance;
    __device__ bool operator()(int i) const {
        int k = i / P, p = i % P;
        Best a = best[i];
        if (a.idx < 0 || -a.d < distance)
            return false;
        Best b = best[(L + k) * P + a.idx];
        if (b.idx != p)
            return false;
        int second = min(a.second, b.second);
        float d = sift_angle(a.d), threshold = ratio * sift_angle(second);
        // The reference rounds acos(double) to float before the strict ratio
        // test. Repeat its rounding for near-boundary pairs only.
        if (fabsf(d - threshold) < 1e-5f) {
            d = float(acos(fmin(1.0, -double(a.d) / 262144.0)));
            threshold = ratio * float(acos(fmin(1.0, -double(second) / 262144.0)));
        }
        return d < threshold;
    }
};

// Stream-only variant. Pairs, counts, offsets, keypoints and SIFT matches
// stay on the GPU for geometric verification and sparse track construction.
__global__ void list_pairs(int n, int2 *list, const byte *descriptors, int *lens, int p) {
    int i = blockIdx.x;
    for (int j = i + 1 + threadIdx.x; j < n; j += blockDim.x)
        list[i * (2 * n - i - 1) / 2 + j - i - 1] = make_int2(i, j);
    __shared__ int length;
    if (threadIdx.x == 0)
        length = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        auto a = reinterpret_cast<const uint4 *>(descriptors + size_t(i * p + j) * 128);
        unsigned v = 0;
        for (int k = 0; k < 8; k++)
            v |= a[k].x | a[k].y | a[k].z | a[k].w;
        if (v)
            atomicMax(&length, j + 1);
    }
    __syncthreads();
    if (!threadIdx.x)
        lens[i] = length;
}
__global__ void append_matches(const Best *best, const int2 *pairs, int L, int Q, const int *kept,
                               const int *count, Match *dst, int *hist, int *written, int cap) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= *count || (*written + t) >= cap)
        return;
    int i = kept[t], k = i / Q;
    Best a = best[i], b = best[(L + k) * Q + a.idx];
    int2 q = pairs[k];
    float s = 1 - sift_angle(a.d) / sift_angle(min(a.second, b.second));
    dst[*written + t] = {float(q.x), float(q.y), float(i % Q), float(a.idx), s};
    atomicAdd(hist + k, 1);
}
// An overflowing batch is reported at readback. Saturate before the signed
// offset can wrap around on dense all-pairs inputs.
__global__ void bump(int *written, int *count, int cap) {
    *written = min(cap + 1, *written + *count);
}
Buffer<int> histogram;
} // namespace
extern "C" int resident_match(const byte *d, int N, int P, int cap, float *out, int *cuts, int *written,
                              float ratio, void *str) {
    auto stream = static_cast<cudaStream_t>(str);
    std::lock_guard<std::mutex> guard(lock);
    int L = N * (N - 1) / 2, Q = (P + 15) / 16 * 16, B = std::min(L, std::min(8192, 8388608 / Q));
    CHECK(desc.reserve(size_t(N) * Q * 8));
    CHECK(norms.reserve(N * Q));
    CHECK(links.reserve(L));
    CHECK(rows.reserve(N));
    CHECK(histogram.reserve(L + 1));
    CHECK(best.reserve(2 * B * Q));
    CHECK(kept.reserve(B * Q));
    CHECK(count.reserve(1));
    CHECK(cudaMemsetAsync(histogram.p, 0, sizeof(int) * (L + 1), stream));
    CHECK(cudaMemsetAsync(written, 0, sizeof(int), stream));
    list_pairs<<<N, 256, 0, stream>>>(N, links.p, d, rows.p, P);
    pack<<<(N * Q + 127) / 128, 256, 0, stream>>>(reinterpret_cast<const unsigned *>(d), desc.p, norms.p, N,
                                                  P, Q);
    auto src = thrust::make_counting_iterator(0);
    size_t tmp = 0, scan = 0;
    AngularMatch test{best.p, B, Q, ratio, floorf(262144.f * cosf(.7f)) + 1.f};
    CHECK(cub::DeviceSelect::If(nullptr, tmp, src, kept.p, count.p, B * Q, test, stream));
    CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan, histogram.p, cuts, L + 1, stream));
    CHECK(scratch.reserve(std::max(tmp, scan)));
    for (int k = 0; k < L; k += B) {
        int len = std::min(B, L - k);
        nearest<<<dim3((Q + 63) / 64, 2 * len), 128, 0, stream>>>(desc.p, norms.p, links.p + k, len, Q,
                                                                  best.p, rows.p);
        test.L = len;
        size_t bytes = scratch.n;
        CHECK(cub::DeviceSelect::If(scratch.p, bytes, src, kept.p, count.p, len * Q, test, stream));
        append_matches<<<(len * Q + 255) / 256, 256, 0, stream>>>(best.p, links.p + k, len, Q, kept.p,
                                                                  count.p, reinterpret_cast<Match *>(out),
                                                                  histogram.p + k, written, cap);
        bump<<<1, 1, 0, stream>>>(written, count.p, cap);
    }
    CHECK(cub::DeviceScan::ExclusiveSum(scratch.p, scan, histogram.p, cuts, L + 1, stream));
    CHECK(cudaGetLastError());
    return 0;
}
