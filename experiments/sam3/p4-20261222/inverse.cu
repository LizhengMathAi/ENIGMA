#include <cuda_runtime.h>
// 288->1008 half-pixel mapping. Each clipped preimage has <= 25 pixels per corner.
__device__ __forceinline__ float edge(float x,float f,int hi){
    float v=__fmul_rn(x,f);
    return hi?v:__fsub_rn(x,v);
}
__global__ void transpose(const float *D, const int4 *R, const float *F, float *Y) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=288*288) return;
    int4 a=R[t/288],b=R[t%288];
    float acc=0;
    #pragma unroll
    for (int c=3;c>=0;--c){
        int y0=(c&2)?a.z:a.x,y1=(c&2)?a.w:a.y;
        int x0=(c&1)?b.z:b.x,x1=(c&1)?b.w:b.y;
        float part=0;
        for(int y=y0;y<y1;y++)
            for(int x=x0;x<x1;x++){
                float d=D[(blockIdx.y*1008+y)*1008+x];
                float g=edge(edge(d,F[y],c&2),F[x],c&1);
                part=__fadd_rn(part,g);
            }
        acc=__fadd_rn(acc,part);
    }
    Y[blockIdx.y*288*288+t]=acc;
}
extern "C" int backward(const float *d,const int4 *r,const float *f,float *y,int b,cudaStream_t stream){
    transpose<<<dim3(288*288/128,b),128,0,stream>>>(d,r,f,y);
    return (int)cudaGetLastError();
}
