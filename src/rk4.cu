// RK4 for a local triple. The operation owner supplies the RHS and reduction term.
// Adapted from staged-physics 26231f6, verification/w01/src/spring.cu.
extern "C" __global__ void step(const double* __restrict__ q, const double* __restrict__ v,
                                double* __restrict__ nq, double* __restrict__ nv,
                                int n, double c, double h, unsigned int* failed) {
    int i = static_cast<int>(blockIdx.x*blockDim.x + threadIdx.x);
    if (i >= n) return;
    double x[5], u[5], second[5];
    const double half = 0.5*h;
    #pragma unroll
    for (int j=0; j<5; ++j) {
        int p=i+j-2;
        p=max(0,min(n-1,p));
        x[j]=q[p];
        u[j]=v[p];
        second[j]=x[j]+half*u[j];
    }
    // Recompute the three neighboring stage derivatives in registers.
    double a[3], b[3], third[3], fourth[3];
    #pragma unroll
    for (int j=0; j<3; ++j) {
        a[j]=force(x[j],x[j+1],x[j+2],c);
        b[j]=force(second[j],second[j+1],second[j+2],c);
        third[j]=x[j+1]+half*(u[j+1]+half*a[j]);
        fourth[j]=x[j+1]+h*(u[j+1]+half*b[j]);
    }
    if (i==0) { third[0]=third[1]; fourth[0]=fourth[1]; }
    if (i==n-1) { third[2]=third[1]; fourth[2]=fourth[1]; }
    double d=force(third[0],third[1],third[2],c);
    double e=force(fourth[0],fourth[1],fourth[2],c);
    double dq=u[2]+2.0*(u[2]+half*a[1])+2.0*(u[2]+half*b[1])+(u[2]+h*d);
    double dv=a[1]+2.0*b[1]+2.0*d+e;
    nq[i]=x[2]+(h/6.0)*dq;
    nv[i]=u[2]+(h/6.0)*dv;
    if (!isfinite(nq[i]) || !isfinite(nv[i])) atomicExch(failed,1u);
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
