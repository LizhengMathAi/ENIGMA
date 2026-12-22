// Map each pixel to its class distribution, then pull the cotangent into
// 4 rectangles of pixels at each destination. No pixel atomics or sorting.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
constexpr int C=150;

__device__ float interp(float a,float b,float f) {
    return __fadd_rn(a,__fmul_rn(__fsub_rn(b,a),f));
}

template<int OUT>
__global__ void pixels(const float* __restrict__ Z, const int64_t* __restrict__ Y,
                       const float* __restrict__ frac, const int* __restrict__ lo,
                       float* __restrict__ loss, int* __restrict__ hits,
                       float* __restrict__ D,int n,int s,int p,int off,int count,float scale) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int b=blockIdx.y;
    if(t>=count) return;
    int x=t%s,y=off+t/s, xx=lo[x],yy=lo[y];
    float u=frac[x],v=frac[y];
    int pixel=(b*s+y)*s+x,target=(int)Y[pixel];
    float scores[C],peak=-INFINITY;
    int label=0;
    int right=(xx<p-1);
    int down=(yy<p-1)*p;
    const float* z=Z+(b*C*p+yy)*p+xx;
    #pragma unroll
    for(int k=0;k<C;k++) {
        const float* a=z+k*p*p;
        float score=interp(interp(a[0],a[right],u),interp(a[down],a[down+right],u),v);
        if(OUT==1) D[(b*C+k)*count+t]=score;
        scores[k]=score;
        if(score>peak){label=k; peak=score;}
    }
    if(OUT==1) return;
    hits[pixel]=int(label==target);
    float sum=0.f;
    #pragma unroll
    for(int k=0;k<C;k++) sum=__fadd_rn(sum,expf(scores[k]-peak));
    float l=logf(sum), ce=0.f;
    #pragma unroll
    for(int k=0;k<C;k++){
        float a=(scores[k]-peak)-l;
        if(k==target) ce=-a;
        float g=fmaf(expf(a),scale,(k==target)?-scale:0.f);
        D[(b*C+k)*count+t]=(target==255)?0.f:g;
    }
    loss[pixel]=ce;
}

__device__ float branch(float d,float f,int plus) {
    float a=__fmul_rn(d,f);
    return plus?a:__fsub_rn(d,a);
}

__global__ void adj(const float* __restrict__ D,const int4* __restrict__ ranges,
                    const float* __restrict__ frac,float* __restrict__ G,int p,int s,
                    int off,int count,int start,int end,int parts) {
    int lane=threadIdx.x;
    int index=blockIdx.x*blockDim.y+threadIdx.y;
    int c=blockIdx.y;
    int i=start+index/p, j=index%p;
    if(i>=end)return;
    int4 a=ranges[i],b=ranges[j];
    float grad=0.f;
    #pragma unroll 1
    for(int corner=3;corner>=0;corner--) {
        int y1=(corner&2)?a.z:a.x,y2=(corner&2)?a.w:a.y;
        int x1=(corner&1)?b.z:b.x,x2=(corner&1)?b.w:b.y;
        int w=x2-x1,len=(y2-y1)*w;
        float g=0;
        int main=len&~31;
        float tail=0.f;
        for(int t=lane;t<len;t+=32){
            int y=y1+t/w, x=x1+t%w;
            float d=D[c*count+(y-off)*s+x];
            float v=branch(branch(d,frac[y],corner&2),frac[x],corner&1);
            if(t<main)g=__fadd_rn(g,v);else tail=v;
        }
        #pragma unroll
        for(int offset=16;offset>0;offset>>=1)g+=__shfl_down_sync(0xffffffff,g,offset);
        for(int k=0;k<len-main;k++)g=__fadd_rn(g,__shfl_sync(0xffffffff,tail,k));
        grad=__fadd_rn(grad,g);
        if(!lane && parts)G[((corner*gridDim.y+c)*p+i)*p+j]=g;
    }
    if(!lane && !parts) G[(c*p+i)*p+j]=grad;
}

extern "C" int compute(const float* z,const int64_t* y,const float* f,const int* low,
                     const int4* r,float* loss,int* hits,float* d,float* g,
                     int n,int s,int p,int offset,int count,int start,int end,int mode,cudaStream_t stream) {
    dim3 grid((count+127)/128,n);
    float scale=1.0f/(n*s*s);
    if(mode==1) pixels<1><<<grid,128,0,stream>>>(z,y,f,low,loss,hits,d,n,s,p,offset,count,scale);
    else if(mode!=2 && mode!=3) pixels<0><<<grid,128,0,stream>>>(z,y,f,low,loss,hits,d,n,s,p,offset,count,scale);
    if(mode!=1 && mode!=4) adj<<<dim3(((end-start)*p+7)/8,n*C),dim3(32,8),0,stream>>>(d,r,f,g,p,s,offset,count,start,end,mode==3);
    return (int)cudaGetLastError();
}
