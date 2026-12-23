// The operation owner supplies force, bath and the checked normal sampler.
// Kernel boundaries make the complete new position stencil visible before B.
extern "C" __global__ void baoa(const double* __restrict__ q, const double* __restrict__ v,
                                double* __restrict__ nq, double* __restrict__ nv,
                                int n, double c, double half, staged_random_v1::U64 seed,
                                const staged_random_v1::U64* next, unsigned int* failed) {
    using staged_random_v1::U64;
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const double u = v[i] + half * force(q[max(0,i-1)],q[i],q[min(n-1,i+1)],c);
    const double r = q[i] + half * u;
    const double z = staged_random_v1::sample_0(seed,*next,static_cast<U64>(i),0ULL);
    const double w = bath(u,z);
    const double x = r + half * w;
    nq[i] = x;
    nv[i] = w;
    if (!isfinite(u) || !isfinite(r) || !isfinite(z) || !isfinite(w) || !isfinite(x))
        atomicExch(failed,1u);
}

// Only the first pass reads next. The caller preflights exhaustion for the
// complete batch. A failed batch must be discarded, including its counter.
extern "C" __global__ void last_kick(const double* q, double* v, int n, double c,
                                     double half, staged_random_v1::U64* next,
                                     unsigned int* failed) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    v[i] += half * force(q[max(0,i-1)],q[i],q[min(n-1,i+1)],c);
    if (!isfinite(v[i])) atomicExch(failed,1u);
    if (i == 0) *next += 1ULL;
}
