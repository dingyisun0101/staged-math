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
