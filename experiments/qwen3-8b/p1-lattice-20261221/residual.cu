#include <cuda_runtime.h>
#include <cuda_bf16.h>
struct alignas(16) Eight {__nv_bfloat16 x[8];};
__global__ void residual(const Eight *o,const Eight *g,float *dst,int t,int p,int q,int r,int a,int b,int c) {
    int idx=(blockIdx.x*blockDim.x+threadIdx.x)/2;
    int parity=threadIdx.x&1;
    int h=blockIdx.y;
    if (idx>=t) return;
    int oi=h/4*p+h%4*q+idx*r+parity,gi=h/4*a+h%4*b+idx*c+parity;
    float z=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        Eight u=o[oi+2*j],v=g[gi+2*j];
        #pragma unroll
        for(int k=0;k<8;k++)z=__fmaf_rn(float(u.x[k]),float(v.x[k]),z);
    }
    z+=__shfl_xor_sync(__activemask(),z,1);
    if(parity==0)dst[h*t+idx]=z;
}
extern "C" int apply(cudaStream_t s,const Eight*o,const Eight*g,float*dst,int t,int p,int q,int r,int a,int b,int c){
    residual<<<dim3((t+63)/64,32),128,0,s>>>(o,g,dst,t,p,q,r,a,b,c);
    return int(cudaGetLastError());
}
