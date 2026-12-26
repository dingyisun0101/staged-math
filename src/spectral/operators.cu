// The scale pass follows each FFT. A shared flag makes a nonfinite step fail.
extern "C" __global__ void apply(double2 *z, const double2 *factor, unsigned n,
                                double scale, unsigned *failed) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double x = z[j].x, y = z[j].y;
    if (factor) {
        double2 f = factor[j];
        z[j] = make_double2(x * f.x - y * f.y, x * f.y + y * f.x);
    } else {
        z[j] = make_double2(x * scale, y * scale);
    }
    if (!isfinite(z[j].x) || !isfinite(z[j].y)) atomicExch(failed, 1u);
}
