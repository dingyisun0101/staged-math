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

extern "C" __global__ void energy(const double* q,const double* v,double* sums,int n,double c) {
    int i=static_cast<int>(blockIdx.x*blockDim.x+threadIdx.x);
    double value=0.0;
    if (i<n) {
        value=term(q[i],v[i],i+1<n ? q[i+1] : q[i],c);
    }
    reduce(value,sums);
}

extern "C" __global__ void total(const double* input,double* output,int n) {
    int i=static_cast<int>(blockIdx.x*blockDim.x+threadIdx.x);
    reduce(i<n ? input[i] : 0.0,output);
}
