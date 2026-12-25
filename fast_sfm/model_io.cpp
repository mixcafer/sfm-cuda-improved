// Pack COLMAP PINHOLE 2D observations and their reciprocal 3D tracks in O(N).
// g++ -O3 -std=c++17 -shared -fPIC fast_sfm/model_io.cpp -o fast_sfm/libmodel_io.so
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstddef>
#include <new>

namespace {
template <typename T> inline void put(uint8_t *dst, T value) {
    std::memcpy(dst, &value, sizeof(value));
}
template <typename T> inline T get(const uint8_t *src) {
    T val;
    std::memcpy(&val, src, sizeof(val));
    return val;
}
struct Point {
    uint32_t count = 0;
    uint32_t next = 0;
    uint32_t last_cam = 0;
    double error = 0;
    uint8_t *data = nullptr;
};
} // namespace

// Python owns buffers for all image observations (24*L) and points (51*M+8*L).
// The header and variable length names in images.bin are written by the caller.
extern "C" const char *pack_tracks(uint32_t n, uint32_t m, uint32_t l, const double *K, const double *poses,
                                   const double *xyz, const uint8_t *colors, const double *obs,
                                   uint32_t *start, uint8_t *images, uint8_t *points) try {
    std::vector<Point> state(m);
    std::vector<uint32_t> cursor(n);
    for (uint32_t t = 0; t < l; ++t) {
        const auto *row = obs + size_t(t) * 4;
        if (!(row[0] >= 0 && row[0] < n && row[1] >= 0 && row[1] < m && row[0] == uint32_t(row[0]) &&
              row[1] == uint32_t(row[1]))) {
            return "Invalid camera or point index in observations";
        }
        ++cursor[uint32_t(row[0])];
        ++state[uint32_t(row[1])].count;
    }
    start[0] = 0;
    for (uint32_t j = 0; j < n; ++j) {
        start[j + 1] = start[j] + cursor[j];
        cursor[j] = start[j];
    }
    auto *p = points;
    for (uint32_t i = 0; i < m; ++i) {
        Point &s = state[i];
        if (s.count < 2)
            return "Point has fewer than two observations";
        s.data = p;
        put(p, uint64_t(i + 1));
        std::memcpy(p + 8, xyz + size_t(i) * 3, 24);
        std::memcpy(p + 32, colors + size_t(i) * 3, 3);
        put(p + 43, uint64_t(s.count));
        p += 51 + size_t(s.count) * 8;
    }
    for (uint32_t t = 0; t < l; ++t) {
        const auto *row = obs + size_t(t) * 4;
        auto *dst = images + size_t(cursor[uint32_t(row[0])]++) * 24;
        std::memcpy(dst, row + 2, 16);
        put(dst + 16, uint64_t(row[1]) + 1);
    }
    for (uint32_t j = 0; j < n; ++j) {
        const auto *T = poses + size_t(j) * 12;
        for (uint32_t k = start[j]; k < start[j + 1]; ++k) {
            const auto *u = images + size_t(k) * 24;
            const uint32_t id = uint32_t(get<uint64_t>(u + 16) - 1);
            Point &s = state[id];
            if (s.last_cam == j + 1)
                return "Observation occurs twice in an image";
            s.last_cam = j + 1;
            auto *link = s.data + 51 + size_t(s.next++) * 8;
            put(link, uint32_t(j + 1));
            put(link + 4, uint32_t(k - start[j]));
            const double *P = xyz + size_t(id) * 3;
            const double x = T[0] * P[0] + T[1] * P[1] + T[2] * P[2] + T[3];
            const double y = T[4] * P[0] + T[5] * P[1] + T[6] * P[2] + T[7];
            const double z = T[8] * P[0] + T[9] * P[1] + T[10] * P[2] + T[11];
            if (!(z > 0 && std::isfinite(z)))
                return "Point behind the camera or invalid depth";
            const double dx = K[0] * x / z + K[2] - get<double>(u);
            const double dy = K[4] * y / z + K[5] - get<double>(u + 8);
            s.error += std::sqrt(dx * dx + dy * dy);
        }
    }
    for (const Point &s : state) {
        if (!std::isfinite(s.error))
            return "Invalid reprojection error";
        put(s.data + 35, s.error / s.count);
    }
    return nullptr;
} catch (const std::bad_alloc &) {
    return "Allocation failed when packing tracks";
}
