// All offsets refer to the same column in the previous generation.
using Real = @type@;
extern "C" __global__ void site_step(const Real *old, Real *out, unsigned size,
                                     unsigned columns, unsigned *failed) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= size) return;
    const unsigned span = size - columns;
    const unsigned left = j >= columns ? j - columns : @left@;
    const unsigned right = j < span ? j + columns : @right@;
@body@
}
