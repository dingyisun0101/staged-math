// Both energy and later partial-sum passes use the same fixed 256-lane tree.
__device__ __forceinline__ void reduce(double value,double* out) {
    __shared__ double block[256];
    int j=static_cast<int>(threadIdx.x);
    block[j]=value;
    #pragma unroll
    for (int stride=128; stride; stride/=2) {
        __syncthreads();
        if (j<stride) block[j]+=block[j+stride];
    }
    if (j==0) out[blockIdx.x]=block[0];
}
