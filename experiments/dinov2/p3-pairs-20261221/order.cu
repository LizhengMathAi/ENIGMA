// Each warp owns 16 query rows. A scalar's two TF32 components are
// prepared once for the entire family, independently of either free axis.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
using u=unsigned;
struct Pair {u a,b,c,d;}; // two large, two small
struct Rows {Pair t[2];};
struct Fr {float x[2][2];};
#ifdef STAGE_PAIRS
__device__ __forceinline__ void merge(Fr &a,Fr &b){
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<2;j++)a.x[i][j]=__fadd_rn(a.x[i][j],b.x[i][j]);
    }
    b=Fr{};
}
#endif

__device__ __forceinline__ u small(float x) {
    float low = x-__uint_as_float(__float_as_uint(x)&0xffffe000u);
    return __float_as_uint(low)+4096u;
}
__device__ __forceinline__ Pair pack(float a,float b) {
    return {__float_as_uint(a),__float_as_uint(b),small(a),small(b)};
}
__global__ void encode(const float *__restrict__ z,uint4 *__restrict__ dst,int n,int pad) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=id%32;
    int h=blockIdx.y,j=blockIdx.z;
    int a=id/256,b=id/32%8;
    int i = j==2 ? 8*a+lane%4 : 8*a+lane/4;
    int col=j==2 ? b*8+lane/4:b*8+lane%4;
    int p=(h/12*n+i)*2304+j*768+(h%12)*64+col;
    float x=i<n ? z[p]:0.f;
    float y=(i+(j==2?4:0)<n)?z[p+(j==2?4*2304:4)]:0.f;
    Pair r=pack(x,y);
    dst[(j*24+h)*pad*32+id]=make_uint4(r.a,r.b,r.c,r.d);
}
__device__ __forceinline__ Pair get(const uint4* p,int i){
    uint4 a=p[i*32];
    return {a.x,a.y,a.z,a.w};
}
template <bool X,bool Y>
__device__ __forceinline__ void dot(Fr &r,const Rows &q,Pair k) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(r.x[0][0]),"+f"(r.x[0][1]),"+f"(r.x[1][0]),"+f"(r.x[1][1])
        : "r"(X?q.t[0].c:q.t[0].a),"r"(X?q.t[1].c:q.t[1].a),
          "r"(X?q.t[0].d:q.t[0].b),"r"(X?q.t[1].d:q.t[1].b),
          "r"(Y?k.c:k.a),"r"(Y?k.d:k.b));
}
__device__ __forceinline__ void product(Fr &r,const Rows &q,Pair k,int variant) {
    if(variant&1){dot<false,true>(r,q,k);dot<true,false>(r,q,k);}
    else{dot<true,false>(r,q,k);dot<false,true>(r,q,k);}
    dot<false,false>(r,q,k);
}
__device__ __forceinline__ float flip(float a,int bit){
    return __shfl_xor_sync(0xffffffff,a,bit);
}
__device__ __forceinline__ float scale(float a,int mode){
    if(mode&2){float e; asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(e):"f"(a));return e;} return exp2f(a);
}
__device__ __forceinline__ Pair convert(float a,float b,int lane){
    const int l=lane%4;
    float c=__shfl_sync(0xffffffff,a,l/2,4),d=__shfl_sync(0xffffffff,b,l/2,4);
    float e=__shfl_sync(0xffffffff,a,2+l/2,4),f=__shfl_sync(0xffffffff,b,2+l/2,4);
    return pack((l&1)?d:c,(l&1)?f:e);
}
__global__ void rows(const uint4* __restrict__ data,float* __restrict__ out,int n,int pad,int variant){
#ifdef FIX_MODE
    variant=0;
#endif
    int lane=threadIdx.x,h=blockIdx.y,t=blockIdx.x*blockDim.y+threadIdx.y;
    if(t*16>=n)return;
    auto q=data+(h*pad+t*16)*32+lane;
    auto k=data+((24+h)*pad)*32+lane;
    auto v=data+((48+h)*pad)*32+lane;
    Rows queries[8];Fr acc[8]={};
    #pragma unroll
    for(int x=0;x<8;x++){
        queries[x].t[0]=get(q,x);
        queries[x].t[1]=get(q,x+8);
    }
    float den[2]={},pivot[2]={-INFINITY,-INFINITY};
    for(int j=0;j<n;j+=64,k+=2048,v+=2048){
        Fr score[8]={};
#ifdef STAGE_PAIRS
        Fr tmp[8]={};
#endif
#ifdef GROUP_X
        #pragma unroll
        for(int g=0;g<8;g+=GROUP_X){
            #pragma unroll
            for(int d=0;d<8;d++){
                #pragma unroll
                for(int x=g;x<g+GROUP_X;x++){
                    if(d==0)product(score[x],queries[d],get(k,8*x+d),variant);
                    else{
                        product(tmp[x],queries[d],get(k,8*x+d),variant);
                        if(d==4||d==7)merge(score[x],tmp[x]);
                    }
                }
            }
        }
#else
        #pragma unroll
        for(int d=0;d<8;d++){
            #pragma unroll
            for(int x=0;x<8;x++){
#ifdef STAGE_PAIRS
                product(tmp[x],queries[d],get(k,8*x+d),variant);
                if(d%4==0||d==7)merge(score[x],tmp[x]);
#else
                product(score[x],queries[d],get(k,8*x+d),variant);
#endif
            }
        }
#endif
        #pragma unroll
        for(int r=0;r<2;r++){
            float mx=pivot[r];
            #pragma unroll
            for(int x=0;x<8;x++){
                #pragma unroll
                for(int b=0;b<2;b++){
                    float val=score[x].x[r][b]*0.18033688011112042f;
                    if(j+x*8+(lane%4)*2+b>=n)val=-INFINITY;
                    score[x].x[r][b]=val;
                    mx=fmaxf(mx,val);
                }
            }
            mx=fmaxf(mx,flip(mx,1));mx=fmaxf(mx,flip(mx,2));
            float a=scale(pivot[r]-mx,variant);
            den[r]=__fmul_rn(den[r],a);pivot[r]=mx;
            #pragma unroll
            for(int l=0;l<2;l++){
                float part=0.f;
                #pragma unroll
                for(int x=4*l;x<4*l+4;x++){
                    #pragma unroll
                    for(int b=0;b<2;b++){
                        float w=scale(score[x].x[r][b]-mx,variant);
                        part=__fadd_rn(part,w);
                        score[x].x[r][b]=w;
                        acc[x].x[r][b]*=a;
                    }
                }
                part+=flip(part,1);part+=flip(part,2);
                den[r]+=part;
            }
        }
#ifdef GROUP_Y
        Rows p[8];
        #pragma unroll
        for(int d=0;d<8;d++){
            #pragma unroll
            for(int r=0;r<2;r++)p[d].t[r]=convert(score[d].x[r][0],score[d].x[r][1],lane);
        }
        #pragma unroll
        for(int g=0;g<8;g+=GROUP_Y){
            #pragma unroll
            for(int d=0;d<8;d++){
                #pragma unroll
                for(int x=g;x<g+GROUP_Y;x++){
                    product(tmp[x],p[d],get(v,8*d+x),variant);
                    if(d==0||d==4||d==7)merge(acc[x],tmp[x]);
                }
            }
        }
#else
        #pragma unroll
        for(int d=0;d<8;d++){
            Rows p;
            #pragma unroll
            for(int r=0;r<2;r++)p.t[r]=convert(score[d].x[r][0],score[d].x[r][1],lane);
            #pragma unroll
            for(int x=0;x<8;x++){
#ifdef STAGE_PAIRS
                product(tmp[x],p,get(v,8*d+x),variant);
                if(d%4==0||d==7)merge(acc[x],tmp[x]);
#else
                product(acc[x],p,get(v,8*d+x),variant);
#endif
            }
        }
#endif
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        int row=t*16+r*8+lane/4;
        float norm=__frcp_rn(den[r]);
        if(variant&4)asm("rcp.approx.f32 %0, %1;" : "=f"(norm) : "f"(den[r]));
        #pragma unroll
        for(int x=0;x<8;x++)if(row<n){
            int pos=(h/12*n+row)*768+(h%12)*64+x*8+(lane%4)*2;
            *(float2*)(out+pos)=make_float2(acc[x].x[r][0]*norm,acc[x].x[r][1]*norm);
        }
    }
}
extern "C" int compute(const float* z, uint4* buf,float* y,int n,int variant,cudaStream_t stream){
    int pad=((n+63)/64)*64;
    encode<<<dim3(pad/8,24,3),256,0,stream>>>(z,buf,n,pad);
#ifndef WARPS
#define WARPS 4
#endif
    rows<<<dim3((pad/16+WARPS-1)/WARPS,24),dim3(32,WARPS),0,stream>>>(buf,y,n,pad,variant);
    return int(cudaGetLastError());
}
