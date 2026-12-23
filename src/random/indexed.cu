// IndexedSplitMix64 v1. The host supplies the resolved seed and purpose.
// Keep the integer mapping and sampler coordinates aligned with indexed.rs.
namespace staged_random_v1 {
using U64 = unsigned long long;

__device__ __forceinline__ U64 splitmix64(U64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ __forceinline__ U64 mix(U64 state, U64 coordinate) {
    return splitmix64(state ^ splitmix64(coordinate + 0x9e3779b97f4a7c15ULL));
}

enum class IndexStatus { success, empty, exhausted };

// Repeated calls on the same event reuse the same draw coordinates.
struct Event {
    U64 prefix;
    __device__ U64 word(U64 draw) const { return mix(prefix, draw); }

    __device__ float unit_f32(U64 draw) const {
        return static_cast<float>(word(draw) >> 40) * (1.0f / 16777216.0f);
    }
    __device__ double unit_f64(U64 draw) const {
        return static_cast<double>(word(draw) >> 11) * (1.0 / 9007199254740992.0);
    }
    __device__ float standard_normal_f32() const {
        const float u = (static_cast<float>(word(0) >> 41) + 0.5f) / 8388608.0f;
        return sqrtf(-2.0f * logf(u)) * cosf(6.2831853071795864769f * unit_f32(1));
    }
    __device__ double standard_normal_f64() const {
        const double u = (static_cast<double>(word(0) >> 11) + 0.5) / 9007199254740992.0;
        return sqrt(-2.0 * log(u)) * cos(6.2831853071795864769 * unit_f64(1));
    }
    // Only a successful selection publishes an index.
    __device__ IndexStatus uniform_index(U64 upper, U64 &index) const {
        if (upper == 0) return IndexStatus::empty;
        const U64 threshold = (0ULL - upper) % upper;
        for (U64 draw = 0; ; ++draw) {
            const U64 value = word(draw);
            if (value * upper >= threshold) {
                index = __umul64hi(value, upper);
                return IndexStatus::success;
            }
            if (draw == ~0ULL) return IndexStatus::exhausted;
        }
    }
};

struct Step {
    U64 prefix;
    __device__ Event event(U64 item, U64 component) const {
        return Event{mix(mix(prefix, item), component)};
    }
};

__device__ __forceinline__ Step at(U64 seed, U64 step, U64 purpose) {
    const U64 initial = splitmix64(seed ^ 0x6a09e667f3bcc909ULL);
    return Step{mix(mix(initial, step), purpose)};
}
} // namespace staged_random_v1
