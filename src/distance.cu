// cartesian-distance-v1. See distance.rs for the rounding argument.
// Inputs to length are finite binary64 displacement components.
namespace staged_distance_v1 {
using Word = unsigned long long;
constexpr Word unit = 1ULL << 52;
constexpr Word one = 1023ULL * unit;
constexpr Word infinity = 2047ULL * unit;

__device__ __forceinline__ Word magnitude(double x) {
    return static_cast<Word>(__double_as_longlong(x)) & 0x7fffffffffffffffULL;
}

__device__ __forceinline__ double value(Word bits) {
    return __longlong_as_double(static_cast<long long>(bits));
}

__device__ __forceinline__ double scaled(Word bits, Word gap) {
    const Word base = one - gap * unit;
    const double x = value(base | (bits & (unit - 1ULL)));
    return bits < unit ? __dsub_rn(x, value(base)) : x;
}

__device__ __forceinline__ Word twice(Word bits) {
    return 2ULL * ((bits & (unit - 1ULL)) | (bits < unit ? 0ULL : unit));
}

// Two words suffice for the largest squared half-unit midpoint. Use
// integer multiply-high so the caller needs no compiler int128 extension.
struct Wide { Word hi, lo; };

__device__ __forceinline__ Wide square(Word x) {
    return Wide{__umul64hi(x, x), x * x};
}

__device__ __forceinline__ bool above(Word i, Wide squared, bool tail) {
    const Word midpoint = i < 2ULL * unit ? 2ULL * i + 1ULL : 4ULL * (i - unit) + 2ULL;
    const Wide boundary = square(midpoint);
    if (squared.hi != boundary.hi) return squared.hi > boundary.hi;
    if (squared.lo != boundary.lo) return squared.lo > boundary.lo;
    return tail || (i & 1ULL) != 0ULL;
}

__device__ __forceinline__ double combine(double a, double b) {
    const Word left = magnitude(a), right = magnitude(b);
    const Word x = left > right ? left : right;
    const Word y = left > right ? right : left;
    if (y == 0ULL || x == infinity) return value(x);
    const Word exponent = x < unit ? 1ULL : x >> 52;
    const Word gap = exponent - (y < unit ? 1ULL : y >> 52);
    if (gap >= 27ULL) return value(x);

    const double high = scaled(x, 0ULL), low = scaled(y, gap);
    const double root = __dsqrt_rn(__dadd_rn(__dmul_rn(high, high), __dmul_rn(low, low)));
    Word i = root < 1.0 ? magnitude(__dadd_rn(1.0, root)) - one
                        : magnitude(root) - (one - unit);

    Wide squared = square(twice(x));
    Wide small = square(twice(y));
    const Word shift = 2ULL * gap;
    bool tail = false;
    if (shift != 0ULL) {
        // 2 <= shift <= 52, so the discarded bits are in the low word.
        tail = (small.lo & ((1ULL << shift) - 1ULL)) != 0ULL;
        small.lo = (small.lo >> shift) | (small.hi << (64ULL - shift));
        small.hi >>= shift;
    }
    squared.lo += small.lo;
    squared.hi += small.hi + static_cast<Word>(squared.lo < small.lo);
    while (above(i, squared, tail)) ++i;
    while (i > 0ULL && !above(i - 1ULL, squared, tail)) --i;
    const Word bits = (exponent - 1ULL) * unit + i;
    return value(bits < infinity ? bits : infinity);
}

template<int D>
__device__ __forceinline__ double length(const double* displacement) {
    static_assert(D > 0, "positive spatial dimension required");
    double result = 0.0;
    for (int j = 0; j < D; ++j) result = combine(result, displacement[j]);
    return result;
}
} // namespace staged_distance_v1
