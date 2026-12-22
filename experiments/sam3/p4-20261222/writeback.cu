#include <cuda_runtime.h>
#include <cmath>

struct Item {float *p,*g,*m,*v; int n, start;};
struct Table {Item a[64]; int count;};
struct Coef {double a,b,decay,step,root,eps;};

template<bool Wide>
__global__ void apply(Table table, Coef c, const float *clip) {
    int lo=0,hi=table.count;
    while(lo+1<hi) {
        int mid=(lo+hi)/2;
        if(table.a[mid].start<=blockIdx.x) lo=mid;
        else hi=mid;
    }
    Item t=table.a[lo];
    int base=(blockIdx.x-t.start)*2048;
    #pragma unroll 8
    for(int i=base+threadIdx.x;i<base+2048 && i<t.n;i+=256) {
        float g=t.g[i],m=t.m[i],v=t.v[i],p=t.p[i];
        if(clip){
            g=__fmul_rn(g,*clip);
            t.g[i]=g;
        }
        if constexpr(Wide) {
            double dm=c.a*m+(1.-c.a)*g;
            double dv=c.b*v+(1.-c.b)*g*g;
            t.p[i]=c.decay*p+c.step*dm/(sqrt(dv)/c.root+c.eps);
            t.m[i]=dm;t.v[i]=dv;
        } else {
            m=__fmaf_rn(float(1.-c.a),__fsub_rn(g,m),m);
            v=__fmaf_rn(__fmul_rn(g,g),float(1.-c.b),__fmul_rn(float(c.b),v));
            float denom=__fadd_rn(__fdiv_rn(__fsqrt_rn(v),float(c.root)),float(c.eps));
            p=__fmaf_rn(__fdiv_rn(m,denom),float(c.step),__fmul_rn(p,float(c.decay)));
            t.p[i]=p;t.m[i]=m;t.v[i]=v;
        }
    }
}
extern "C" int update(Item *items,int n,Coef *c,int wide,cudaStream_t stream,const float *clip){
    for(int off=0;off<n;off+=64){
        Table t;
        t.count=(n-off>64?64:n-off);
        int blocks=0;
        for(int j=0;j<t.count;j++){
            t.a[j]=items[off+j];t.a[j].start=blocks;
            blocks+=(t.a[j].n+2047)/2048;
        }
        if(!blocks)continue;
        if(wide)apply<true><<<blocks,256,0,stream>>>(t,*c,clip);
        else apply<false><<<blocks,256,0,stream>>>(t,*c,clip);
        auto status=cudaGetLastError();
        if(status!=cudaSuccess)return status;
    }
    return 0;
}
