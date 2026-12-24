// Nearest Cartesian displacement. Keep the half-period convention and
// subtraction residual identical to geometry.rs. Inputs must be finite.
namespace staged_geometry_v1 {
__device__ __forceinline__ double centered(double x, double period) {
    const double r = fabs(x) < period ? x : fmod(x, period);
    const double other = __dsub_rn(period, fabs(r));
    if (r > other) return __dsub_rn(r, period);
    if (r <= -other) return __dadd_rn(r, period);
    return r;
}

__device__ __forceinline__ double nearest(double from, double to, double period) {
    const double a = centered(from, period);
    const double b = centered(to, period);
    if (a == b) return 0.0;
    const double delta = __dsub_rn(b, a);
    const double other = __dsub_rn(period, fabs(delta));
    if (fabs(delta) < other) return delta;
    const double tail = fabs(b) >= fabs(a)
        ? __dsub_rn(-a, __dsub_rn(delta, b))
        : __dsub_rn(b, __dadd_rn(delta, a));
    if (fabs(delta) == other && (tail == 0.0 || (tail < 0.0) != (delta < 0.0))) {
        return delta;
    }
    return __dadd_rn(__dsub_rn(delta, copysign(period, delta)), tail);
}

// Null periods select open space. An overflowing open difference lies
// outside every finite search radius. Never use a partial displacement.
template<int D>
__device__ __forceinline__ bool displacement(
        const double* from, const double* to, const double* periods, double* out) {
    static_assert(D > 0, "positive spatial dimension required");
    for (int j = 0; j < D; ++j) {
        const double d = periods ? nearest(from[j], to[j], periods[j])
                                 : __dsub_rn(to[j], from[j]);
        if (!isfinite(d)) return false;
        out[j] = d;
    }
    return true;
}
} // namespace staged_geometry_v1
