// CUDA implementation of scale-invariant feature transform (Lowe, IJCV 2004).
// Build: nvcc -std=c++17 -O3 --use_fast_math -arch=sm_120 -Xcompiler=-fPIC -shared sift_cuda.cu -o
// libsift_cuda.so
#include <cuda_runtime.h>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <vector>
#include <cstdint>
#include <climits>

namespace {
using byte = unsigned char;
using Key = unsigned long long;
constexpr int scales = 3, layers = scales + 3, max_octaves = 6, border = 5, bins = 36;
constexpr float pi = 3.14159265358979323846f, turns = 1.f / (2.f * pi);
struct Octave {
    float *g;
    int w, h;
    float scale;
};
struct Pyramid {
    Octave o[max_octaves];
};
__device__ float coeff[layers][12];

template <class T> struct Buffer {
    T *p = nullptr;
    size_t capacity = 0;
    cudaError_t reserve(size_t n) {
        if (n <= capacity)
            return cudaSuccess;
        if (p)
            cudaFree(p);
        p = nullptr;
        capacity = 0;
        auto err = cudaMalloc(&p, n * sizeof(T));
        if (err == cudaSuccess)
            capacity = n;
        return err;
    }
};
struct Workspace {
    Buffer<byte> gray, desc, scratch;
    Buffer<float> levels, temp, angles;
    Buffer<int> offsets, count;
    Buffer<unsigned> seen;
    Buffer<Key> score, rank;
    Buffer<float4> keys, ordered, assigned;
    Buffer<float2> orientations, xy;
};
Workspace w;
std::mutex lock;
#define CUDA_CHECK(x)                                                                                      \
    do {                                                                                                   \
        cudaError_t code = (x);                                                                            \
        if (code != cudaSuccess)                                                                           \
            return int(code);                                                                              \
    } while (0)

__global__ void start_level(const byte *src, int h, int width, Octave o, bool upscale) {
    int i = blockIdx.x * 32 + threadIdx.x, j = blockIdx.y * 8 + threadIdx.y, n = blockIdx.z;
    if (i >= o.w || j >= o.h)
        return;
    src += size_t(n) * width * h;
    float v;
    if (upscale) {
        int x = i / 2, y = j / 2, x1 = min(width - 1, x + (i & 1)), y1 = min(h - 1, y + (j & 1));
        v = .25f * (src[y * width + x] + src[y * width + x1] + src[y1 * width + x] + src[y1 * width + x1]);
    } else
        v = src[j * width + i];
    o.g[(size_t(n) * layers * o.h + j) * o.w + i] = v;
}
__global__ void decimate(Octave prev, Octave cur) {
    int i = blockIdx.x * 32 + threadIdx.x, j = blockIdx.y * 8 + threadIdx.y, n = blockIdx.z;
    if (i >= cur.w || j >= cur.h)
        return;
    cur.g[(size_t(n) * layers * cur.h + j) * cur.w + i] =
        prev.g[((size_t(n) * layers + scales) * prev.h + 2 * j) * prev.w + 2 * i];
}

template <int R, bool horiz> __global__ void pass(Octave o, float *tmp, int layer) {
    int x = threadIdx.x, y = threadIdx.y, i = blockIdx.x * 32 + x, j = blockIdx.y * 8 + y;
    if (i >= o.w || j >= o.h)
        return;
    int n = blockIdx.z, k = j * o.w + i;
    size_t hw = size_t(o.w) * o.h;
    float *g = o.g + hw * (size_t(n) * layers + layer);
    float *intermediate = tmp + hw * n;
    const float *src = horiz ? (layer ? g - hw : g) : intermediate;
    float v = src[k] * coeff[layer][0];
#pragma unroll
    for (int d = 1; d <= R; ++d) {
        int a = horiz ? k - min(d, i) : k - min(d, j) * o.w;
        int b = horiz ? k + min(d, o.w - i - 1) : k + min(d, o.h - j - 1) * o.w;
        v += coeff[layer][d] * (src[a] + src[b]);
    }
    (horiz ? intermediate : g)[k] = v;
}
template <int R> void blur(dim3 grid, dim3 block, Octave o, float *tmp, int layer, cudaStream_t stream) {
    pass<R, true><<<grid, block, 0, stream>>>(o, tmp, layer);
    pass<R, false><<<grid, block, 0, stream>>>(o, tmp, layer);
}

struct Difference {
    const float *p;
    int hw;
    __device__ __forceinline__ float operator()(int k) const { return p[hw + k] - p[k]; }
};

// One candidate per local extremum in a 3 x 3 x 3 DoG neighbourhood.
__global__ void extrema(Octave o, int level, int octave, float contrast, float edge, int cap, int *counts,
                        unsigned *seen, Key *score, float4 *keys) {
    int width = o.w, h = o.h, hw = width * h, n = blockIdx.z;
    int x = blockIdx.x * 32 + threadIdx.x + border, y = blockIdx.y * 8 + threadIdx.y + border;
    if (x >= width - border || y >= h - border)
        return;
    auto image = o.g + size_t(n) * layers * hw;
    Difference D{image + level * hw + y * width + x, hw};
    float val = D(0), sign = val > 0 ? 1.f : -1.f;
    float mag = fabsf(val);
    if (mag < contrast * .5f)
        return;
    if (sign * D(-1) >= mag || sign * D(1) > mag || sign * D(-width) >= mag || sign * D(width) > mag)
        return;
    if (sign * D(-hw) >= mag || sign * D(hw) > mag)
        return;
#pragma unroll
    for (int dz = -1; dz <= 1; ++dz) {
#pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (abs(dx) + abs(dy) + abs(dz) <= 1)
                    continue;
                int diff = dz * hw + dy * width + dx;
                float q = sign * D(diff);
                if (q > mag || (diff < 0 && q == mag))
                    return;
            }
        }
    }
    float ox = 0, oy = 0, os = 0, sub = 0;
    for (int it = 0; it < 5; ++it) {
        float c = D(0);
        float gx = .5f * (D(1) - D(-1)), gy = .5f * (D(width) - D(-width)), gs = .5f * (D(hw) - D(-hw));
        float a = D(1) + D(-1) - 2 * c, d = D(width) + D(-width) - 2 * c, f = D(hw) + D(-hw) - 2 * c;
        float b = .25f * (D(width + 1) + D(-width - 1) - D(width - 1) - D(1 - width));
        float u = .25f * (D(hw + 1) + D(-hw - 1) - D(hw - 1) - D(1 - hw));
        float e = .25f * (D(hw + width) + D(-hw - width) - D(hw - width) - D(width - hw));
        float A = d * f - e * e, B = u * e - b * f, C = b * e - u * d, E = a * f - u * u, F = b * u - a * e,
              G = a * d - b * b;
        float det = a * A + b * B + u * C;
        if (fabsf(det) < 1e-8f)
            return;
        ox = -(A * gx + B * gy + C * gs) / det;
        oy = -(B * gx + E * gy + F * gs) / det;
        os = -(C * gx + F * gy + G * gs) / det;
        float maxoff = fmaxf(fabsf(os), fmaxf(fabsf(ox), fabsf(oy)));
        if (maxoff < .5f) {
            sub = fabsf(c + .5f * (ox * gx + oy * gy + os * gs));
            if (sub < contrast || G <= 0 || (a + d) * (a + d) >= edge * G)
                return;
            break;
        }
        if (maxoff > 2.5f || it == 4)
            return;
        x += __float2int_rn(ox);
        y += __float2int_rn(oy);
        level += __float2int_rn(os);
        if (x < border || x >= width - border || y < border || y >= h - border || level < 1 ||
            level > scales)
            return;
        D.p = image + level * hw + y * width + x;
    }
    unsigned flat = (level - 1) * hw + y * width + x;
    int stride = (scales * hw + 31) / 32;
    unsigned bit = 1u << (flat & 31);
    if (atomicOr(seen + n * stride + flat / 32, bit) & bit)
        return;
    int k = atomicAdd(counts + n, 1);
    if (k >= cap)
        return;
    int id = n * cap + k;
    float sigma = 1.6f * exp2f((level + os) / float(scales));
    keys[id] = make_float4(x + ox, y + oy, sigma, float(octave * layers + level));
    // Give coarse, repeatable extrema priority when a textured image fills
    // the budget. Doubling scale offsets a 64-fold difference in contrast.
    const float priority = sub * powf(o.scale * sigma, 6.f);
    score[id] = (Key(__float_as_uint(priority)) << 32) | (unsigned(octave) << 28) | flat;
}

__device__ inline const float *sample_layer(const Pyramid &pyr, int n, float4 key, Octave &o) {
    int tag = int(key.w);
    o = pyr.o[tag / layers];
    return o.g + (size_t(n) * layers + tag % layers) * o.w * o.h;
}
__device__ inline float vote_angle(float dx, float dy) {
    return atan2f(dy, dx) * turns;
}
__global__ void orientations(Pyramid pyr, const float4 *ordered, const int *count, int cap, int limit,
                             float2 *out) {
    int id = blockIdx.x, n = id / limit, p = id % limit, t = threadIdx.x;
    if (p >= count[n]) {
        if (!t)
            out[id] = make_float2(-2, -2);
        return;
    }
    float4 key = ordered[n * cap + p];
    Octave o;
    auto img = sample_layer(pyr, n, key, o);
    int W = o.w, x = __float2int_rn(key.x), y = __float2int_rn(key.y);
    float sigma = 1.5f * key.z;
    int r = __float2int_rn(3.f * sigma), span = 2 * r + 1;
    __shared__ unsigned votes[bins];
    __shared__ float hist[bins];
    if (t < bins)
        votes[t] = 0;
    __syncthreads();
    for (int j = t; j < span * span; j += 128) {
        int u = j % span - r, v = j / span - r, i = x + u, k = y + v;
        if (i < 1 || i >= W - 1 || k < 1 || k >= o.h - 1)
            continue;
        const float *src = img + k * W + i;
        float dx = src[1] - src[-1], dy = src[W] - src[-W];
        float m = sqrtf(dx * dx + dy * dy) * __expf(-.5f * float(u * u + v * v) / (sigma * sigma));
        int b = __float2int_rn(vote_angle(dx, dy) * bins);
        if (b < 0)
            b += bins;
        atomicAdd(votes + b, __float2uint_rn(m * 4096.f));
    }
    __syncthreads();
    if (t < bins) {
        int k = t + bins;
        hist[t] = 6.f * votes[t] + 4.f * (votes[(k - 1) % bins] + votes[(k + 1) % bins]) +
                  votes[(k - 2) % bins] + votes[(k + 2) % bins];
    }
    __syncthreads();
    if (t == 0) {
        float a = -2, b = -2, top = 0, second = 0;
        for (int k = 0; k < bins; ++k) {
            float y = hist[k], x = hist[(k + bins - 1) % bins], z = hist[(k + 1) % bins];
            if (y > x && y >= z && y > second) {
                float angle = (k + .5f * (x - z) / (x + z - 2.f * y)) * (1.f / bins);
                if (y > top) {
                    second = top;
                    b = a;
                    a = angle;
                    top = y;
                } else {
                    second = y;
                    b = angle;
                }
            }
        }
        out[id] = make_float2(a, second > .8f * top ? b : -2.f);
    }
}

// Keep one direction per strongest feature. Use remaining capacity for
// secondary peaks in deterministic order of detector response.
__global__ void assign(const float4 *ordered, const int *count, int cap, int P, const float2 *ori,
                       float4 *assigned, float *angle) {
    int n = blockIdx.x, t = threadIdx.x;
    int total = min(count[n], P);
    for (int j = t; j < total; j += 128) {
        assigned[n * P + j] = ordered[n * cap + j];
        angle[n * P + j] = ori[n * P + j].x;
    }
    if (!t) {
        int extra = total;
        for (int j = 0; j < total && extra < P; ++j) {
            float b = ori[n * P + j].y;
            if (b <= -1.f)
                continue;
            assigned[n * P + extra] = ordered[n * cap + j];
            angle[n * P + extra] = b;
            ++extra;
        }
        for (int j = extra; j < P; ++j)
            angle[n * P + j] = -2.f;
    }
}

__device__ __forceinline__ void addhist(unsigned *H, int x, int y, int a, int b, float wa, float wb,
                                        float w) {
    if (unsigned(x) >= 4 || unsigned(y) >= 4)
        return;
    unsigned *cell = H + (4 * y + x) * 8;
    atomicAdd(cell + a, __float2uint_rn(wa * w));
    atomicAdd(cell + b, __float2uint_rn(wb * w));
}
__global__ void descriptor(Pyramid pyr, const float4 *keys, const float *angles, int P, float2 *xy,
                           byte *desc, bool root) {
    int id = blockIdx.x, t = threadIdx.x, n = id / P;
    float theta = angles[id];
    if (theta <= -1.f) {
        if (t == 0)
            xy[id] = make_float2(0, 0);
        desc[id * 128 + t] = 0;
        return;
    }
    float4 key = keys[id];
    Octave o;
    auto img = sample_layer(pyr, n, key, o);
    if (!t)
        xy[id] = make_float2(key.x * o.scale + .5f, key.y * o.scale + .5f);
    int X = __float2int_rn(key.x), Y = __float2int_rn(key.y), W = o.w;
    float c, s;
    __sincosf(theta * (2 * pi), &s, &c);
    float hist_width = 3.f * key.z;
    c /= hist_width;
    s /= hist_width;
    int r = __float2int_rn(3.535533906f * hist_width), span = 2 * r + 1;
    __shared__ unsigned H[128];
    __shared__ float sum[4];
    H[t] = 0;
    __syncthreads();
    for (int j = t; j < span * span; j += 128) {
        int u = j % span - r, v = j / span - r, x = X + u, y = Y + v;
        float a = c * u + s * v, b = c * v - s * u;
        if (fabsf(a) >= 2.5f || fabsf(b) >= 2.5f || x < 1 || x >= W - 1 || y < 1 || y >= o.h - 1)
            continue;
        const float *src = img + y * W + x;
        float dx = src[1] - src[-1], dy = src[W] - src[-W];
        float m = sqrtf(dx * dx + dy * dy) * __expf(-.125f * (a * a + b * b)) * 4096.f;
        float rot = (vote_angle(dx, dy) - theta) * 8.f;
        int az = __float2int_rd(rot), k = az & 7, l = (az + 1) & 7;
        float wb = m * (rot - az), wa = m - wb;
        a += 1.5f;
        b += 1.5f;
        int ax = __float2int_rd(a), ay = __float2int_rd(b);
        float fx = a - ax, fy = b - ay;
        addhist(H, ax, ay, k, l, wa, wb, (1 - fx) * (1 - fy));
        addhist(H, ax + 1, ay, k, l, wa, wb, fx * (1 - fy));
        addhist(H, ax, ay + 1, k, l, wa, wb, (1 - fx) * fy);
        addhist(H, ax + 1, ay + 1, k, l, wa, wb, fx * fy);
    }
    __syncthreads();
    float f = H[t], sq = f * f;
    for (int i = 16; i; i >>= 1)
        sq += __shfl_xor_sync(~0u, sq, i);
    if (!(t & 31))
        sum[t / 32] = sq;
    __syncthreads();
    f = fminf(f, .2f * sqrtf(sum[0] + sum[1] + sum[2] + sum[3]));
    sq = root ? f : f * f;
    for (int i = 16; i; i >>= 1)
        sq += __shfl_xor_sync(~0u, sq, i);
    __syncthreads();
    if (!(t & 31))
        sum[t / 32] = sq;
    __syncthreads();
    float denom = sum[0] + sum[1] + sum[2] + sum[3] + 1.e-10f;
    float val = root ? sqrtf(f / denom) : f * rsqrtf(denom);
    desc[id * 128 + t] = min(255, __float2int_rn(val * 512.f));
}

__global__ void level_offsets(int *offsets, int n, int cap) {
    if (threadIdx.x <= n)
        offsets[threadIdx.x] = threadIdx.x * cap;
}
__global__ void setup_blur(bool upscale) {
    int i = threadIdx.x;
    int radii[] = {5, 4, 5, 6, 8, 10};
    double prev = i ? 1.6 * exp2((i - 1) / 3.) : (upscale ? 1. : .5);
    double sigma = 1.6 * exp2(i / 3.), variance = sigma * sigma - prev * prev;
    double sum = 0;
    for (int j = 0; j <= radii[i]; ++j)
        sum += (j ? 2 : 1) * exp(-.5 * j * j / variance);
    for (int j = 0; j <= radii[i]; ++j)
        coeff[i][j] = float(exp(-.5 * j * j / variance) / sum);
}
int chunk(const byte *src, int n, int height, int width, int P, int cap, bool upscale, bool root,
          float contrast, float edge, float2 *xy, byte *desc, bool device, cudaStream_t stream) {
    const int W = upscale ? 2 * width : width, H = upscale ? 2 * height : height;
    int oct = 0;
    size_t total = 0, hw = size_t(H) * W;
    while (oct < max_octaves && (W >> oct) >= 16 && (H >> oct) >= 16) {
        total += size_t(W >> oct) * (H >> oct) * layers;
        ++oct;
    }
    CUDA_CHECK(w.levels.reserve(total * n));
    CUDA_CHECK(w.temp.reserve(hw * n));
    if (!device)
        CUDA_CHECK(w.gray.reserve(size_t(height) * width * n));
    CUDA_CHECK(w.seen.reserve(n * ((hw * scales + 31) / 32)));
    CUDA_CHECK(w.count.reserve(n));
    CUDA_CHECK(w.offsets.reserve(n + 1));
    CUDA_CHECK(w.score.reserve(size_t(n) * cap));
    CUDA_CHECK(w.rank.reserve(size_t(n) * cap));
    CUDA_CHECK(w.keys.reserve(size_t(n) * cap));
    CUDA_CHECK(w.ordered.reserve(size_t(n) * cap));
    CUDA_CHECK(w.orientations.reserve(n * P));
    CUDA_CHECK(w.assigned.reserve(n * P));
    CUDA_CHECK(w.angles.reserve(n * P));
    if (!device)
        CUDA_CHECK(w.xy.reserve(n * P));
    if (!device)
        CUDA_CHECK(w.desc.reserve(n * P * 128));
    if (!device)
        CUDA_CHECK(cudaMemcpy(w.gray.p, src, size_t(n) * height * width, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemsetAsync(w.count.p, 0, n * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(w.score.p, 0, size_t(n) * cap * sizeof(Key), stream));
    Pyramid pyr{};
    size_t offset = 0;
    dim3 block(32, 8);
    for (int i = 0; i < oct; ++i) {
        Octave o{w.levels.p + offset, W >> i, H >> i, float(1 << i) / (upscale ? 2.f : 1.f)};
        pyr.o[i] = o;
        size_t size = size_t(o.h) * o.w;
        offset += size * n * layers;
        dim3 grid((o.w + 31) / 32, (o.h + 7) / 8, n);
        if (!i) {
            start_level<<<grid, block, 0, stream>>>(device ? src : w.gray.p, height, width, o, upscale);
            blur<5>(grid, block, o, w.temp.p, 0, stream);
        } else {
            decimate<<<grid, block, 0, stream>>>(pyr.o[i - 1], o);
        }
        blur<4>(grid, block, o, w.temp.p, 1, stream);
        blur<5>(grid, block, o, w.temp.p, 2, stream);
        blur<6>(grid, block, o, w.temp.p, 3, stream);
        blur<8>(grid, block, o, w.temp.p, 4, stream);
        blur<10>(grid, block, o, w.temp.p, 5, stream);
        CUDA_CHECK(
            cudaMemsetAsync(w.seen.p, 0, n * ((size * scales + 31) / 32) * sizeof(unsigned), stream));
        for (int j = 1; j <= scales; ++j)
            extrema<<<grid, block, 0, stream>>>(o, j, i, contrast, edge, cap, w.count.p, w.seen.p,
                                                w.score.p, w.keys.p);
        CUDA_CHECK(cudaGetLastError());
    }
    level_offsets<<<1, 512, 0, stream>>>(w.offsets.p, n, cap);
    size_t required = 0;
    auto sort = [&](byte *mem) {
        return cub::DeviceSegmentedRadixSort::SortPairsDescending(
            mem, required, w.score.p, w.rank.p, w.keys.p, w.ordered.p, n * cap, n, w.offsets.p,
            w.offsets.p + 1, 0, 64, stream);
    };
    CUDA_CHECK(sort(nullptr));
    CUDA_CHECK(w.scratch.reserve(required));
    CUDA_CHECK(sort(w.scratch.p));
    orientations<<<n * P, 128, 0, stream>>>(pyr, w.ordered.p, w.count.p, cap, P, w.orientations.p);
    assign<<<n, 128, 0, stream>>>(w.ordered.p, w.count.p, cap, P, w.orientations.p, w.assigned.p,
                                  w.angles.p);
    descriptor<<<n * P, 128, 0, stream>>>(pyr, w.assigned.p, w.angles.p, P, device ? xy : w.xy.p,
                                          device ? desc : w.desc.p, root);
    CUDA_CHECK(cudaGetLastError());
    if (device)
        return 0;
    CUDA_CHECK(cudaMemcpy(xy, w.xy.p, n * P * sizeof(float2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(desc, w.desc.p, size_t(n) * P * 128, cudaMemcpyDeviceToHost));
    return 0;
}
} // namespace
static int run_sift(const byte *input, int N, int H, int W, int P, int first_octave, int root,
                    float contrast, float edge, float2 *xy, byte *desc, bool device, cudaStream_t stream) {
    std::lock_guard<std::mutex> guard(lock);
    bool upscale = first_octave < 0;
    if (N < 1 || H < 16 || W < 16 || H > 32767 || W > 32767 || P < 1 || P > 8192 || !(edge > 0) || !input ||
        !xy || !desc)
        return int(cudaErrorInvalidValue);
    const int64_t area = (upscale ? 4LL : 1LL) * H * W;
    if (scales * area + 31 > INT_MAX)
        return int(cudaErrorInvalidValue);
    setup_blur<<<1, layers, 0, stream>>>(upscale);
    int batch = std::max(1, std::min(256, int(48000000 / area)));
    // Allow more candidates on high-resolution inputs before response sorting.
    int cap = std::max({16384, 4 * P, int(area / 192)});
    for (int start = 0; start < N; start += batch) {
        int len = std::min(N - start, batch);
        int code = chunk(input + size_t(start) * H * W, len, H, W, P, cap, upscale, root,
                         contrast * 255.f / scales, (edge + 1) * (edge + 1) / edge, xy + size_t(start) * P,
                         desc + size_t(start) * P * 128, device, stream);
        if (code)
            return code;
    }
    return 0;
}

extern "C" int sift_extract(const byte *input, int N, int H, int W, int P, int first_octave, int root,
                            float contrast, float edge, float2 *xy, byte *desc) {
    return run_sift(input, N, H, W, P, first_octave, root, contrast, edge, xy, desc, false, nullptr);
}
extern "C" int sift_device(const byte *input, int N, int H, int W, int P, int first_octave, int root,
                           float contrast, float edge, float2 *xy, byte *desc, void *stream) {
    return run_sift(input, N, H, W, P, first_octave, root, contrast, edge, xy, desc, true,
                    (cudaStream_t)stream);
}
