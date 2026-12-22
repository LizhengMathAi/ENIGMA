#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
template<int V> struct alignas(2*V) Vec {bf a[V];};
template<int N, bool BACK>
__global__ void row_kernel(const bf* __restrict__ x,const bf* __restrict__ w,const bf* __restrict__ dy,
                           bf* __restrict__ out,bf* __restrict__ dw,float* __restrict__ scale,int rows) {
    constexpr int V=N==4096?4:1;
    constexpr int B=N/(32*V);
    int lane=threadIdx.x%32, row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return;
    float sums[4]={0.f,0.f,0.f,0.f};
    const float r=BACK?scale[row]:0.f;
    #pragma unroll 4
    for(int j=0;j<B;j++){
        int t=(32*j+lane)*V;
        Vec<V> a=*reinterpret_cast<const Vec<V>*>(x+row*N+t);
        if constexpr (BACK) {
            Vec<V> y=*reinterpret_cast<const Vec<V>*>(dy+row*N+t);
            Vec<V> h=*reinterpret_cast<const Vec<V>*>(w+t);
            Vec<V> v;
            #pragma unroll
            for(int b=0;b<V;b++){
                float f=float(a.a[b]);
                float g=float(bf(float(h.a[b])*float(y.a[b])));
                v.a[b]=bf(float(y.a[b])*float(bf(f*r)));
                sums[b]+=f*g;
            }
            *reinterpret_cast<Vec<V>*>(dw+row*N+t)=v;
        } else {
            #pragma unroll
            for(int b=0;b<V;b++){
                float f=float(a.a[b]);
                sums[b]+=f*f;
            }
        }
    }
    float sum=sums[0];
    #pragma unroll
    for(int k=1;k<4;k++)sum+=sums[k];
    #pragma unroll
    for(int d=1;d<32;d*=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    sum=__shfl_sync(0xffffffff,sum,0);
    float v=BACK?((sum*(-.5f))*(r*r*r))/float(N):rsqrtf(sum/float(N)+1.e-6f);
    if(!BACK && lane==0)scale[row]=v;
    #pragma unroll 4
    for(int j=0;j<B;j++){
        int t=(32*j+lane)*V;
        Vec<V> a=*reinterpret_cast<const Vec<V>*>(x+row*N+t);
        Vec<V> h=*reinterpret_cast<const Vec<V>*>(w+t);
        Vec<V> z;
        if constexpr (BACK) {
            Vec<V> y=*reinterpret_cast<const Vec<V>*>(dy+row*N+t);
            #pragma unroll
            for(int b=0;b<V;b++){
                float g=float(bf(float(h.a[b])*float(y.a[b])));
                z.a[b]=bf(g*r+v*(2.f*float(a.a[b])));
            }
        } else {
            #pragma unroll
            for(int b=0;b<V;b++)z.a[b]=bf(float(h.a[b])*float(bf(float(a.a[b])*v)));
        }
        *reinterpret_cast<Vec<V>*>(out+row*N+t)=z;
    }
}
extern "C" int apply_row(cudaStream_t stream,int cols,int rows,const bf *x,const bf *w,const bf *dy,bf *out,bf *dw,float *r){
    const int threads=128,blocks=(rows+3)/4;
    #define LAUNCH(n,b) row_kernel<n,b><<<blocks,threads,0,stream>>>(x,w,dy,out,dw,r,rows)
    if(cols==128){if(dy){LAUNCH(128,true);}else{LAUNCH(128,false);}}
    else if(cols==4096){if(dy){LAUNCH(4096,true);}else{LAUNCH(4096,false);}}
    else return -1;
    return int(cudaGetLastError());
}
