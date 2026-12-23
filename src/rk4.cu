// RK4 for a local triple. The operation owner supplies the RHS and reduction term.
// Adapted from staged-physics 26231f6, verification/w01/src/spring.cu.
extern "C" __global__ void step(const double* __restrict__ q, const double* __restrict__ v,
                                double* __restrict__ nq, double* __restrict__ nv,
                                int n, double c, double h, unsigned int* failed) {
    // Lanes 0 and 255 supply the neighboring stage values for the 254 outputs.
    // Clamping the logical center repeats the endpoint's entire derivative.
    __shared__ double third[256], fourth[256];
    const int j=static_cast<int>(threadIdx.x);
    const int index=static_cast<int>(blockIdx.x)*254+j-1;
    const int i=max(0,min(index,n-1));
    const int l=max(0,i-1), r=min(n-1,i+1);
    const double x=q[i], u=v[i], half=h*0.5;
    const double a=force(q[l],x,q[r],c);
    const double b=force(q[l]+half*v[l],x+half*u,q[r]+half*v[r],c);
    const double v2=u+half*a, v3=u+half*b;
    third[j]=x+half*v2;
    fourth[j]=x+h*v3;
    __syncthreads();
    if (j==0 || j==255 || index>=n) return;
    const double d=force(third[j-1],third[j],third[j+1],c);
    const double e=force(fourth[j-1],fourth[j],fourth[j+1],c);
    const double dq=u+2.0*v2+2.0*v3+(u+h*d);
    const double dv=a+2.0*b+2.0*d+e;
    const double next_x=x+(h/6.0)*dq, next_v=u+(h/6.0)*dv;
    nq[i]=next_x;
    nv[i]=next_v;
    if (!isfinite(next_x) || !isfinite(next_v)) atomicExch(failed,1u);
}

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
