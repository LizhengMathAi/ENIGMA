// Alternative inner state updates, using the same table ABI and device gradients.
#define update reference_update
#include "writeback.cu"
#undef update

struct Terms { double lr,wd,bc1,bc2; float a,al,b,bl,r,rl,s,sl,drift,step,root,eps; };

__device__ __forceinline__ float combine(float x,float a,float al,
                                         float y,float b,float bl,float ylow) {
    float u=__fmul_rn(x,a), v=__fmul_rn(y,b), sum=__fadd_rn(u,v);
    float t=__fsub_rn(sum,u);
    float e=__fadd_rn(__fsub_rn(u,__fsub_rn(sum,t)),__fsub_rn(v,t));
    float du=__fmaf_rn(x,al,__fmaf_rn(x,a,-u));
    float dv=__fmaf_rn(ylow,b,__fmaf_rn(y,bl,__fmaf_rn(y,b,-v)));
    return __fadd_rn(sum,__fadd_rn(e,__fadd_rn(du,dv)));
}

template<int Mode>
__global__ void corrected(Table table,Coef c,Terms f,const float *clip){
    int lo=0,hi=table.count;
    while(lo+1<hi) {
        int mid=(lo+hi)/2;
        if(table.a[mid].start<=blockIdx.x) lo=mid;
        else hi=mid;
    }
    Item t=table.a[lo];
    int base=(blockIdx.x-t.start)*2048;
    #pragma unroll 4
    for(int i=base+threadIdx.x;i<base+2048 && i<t.n;i+=256) {
        float g=t.g[i],m=t.m[i],v=t.v[i],p=t.p[i];
        if(clip){g=__fmul_rn(g,*clip);t.g[i]=g;}
        double dm=0.,dv=0.;
        if constexpr(Mode==1){
            m=__fmaf_rn(f.r,__fsub_rn(g,m),m);
            v=__fmaf_rn(__fmul_rn(g,g),f.s,__fmul_rn(f.b,v));
        } else if constexpr(Mode==2){
            float square=__fmul_rn(g,g);
            m=combine(m,f.a,f.al,g,f.r,f.rl,0.f);
            v=combine(v,f.b,f.bl,square,f.s,f.sl,__fmaf_rn(g,g,-square));
        } else if constexpr(Mode==3) {
            m=float(c.a*double(m)+(1.-c.a)*double(g));
            v=float(c.b*double(v)+(1.-c.b)*(double(g)*double(g)));
        } else {
            // Match the independent reference's rounding of each intermediate.
            dm=__dadd_rn(__dmul_rn(c.a,m),__dmul_rn(1.-c.a,g));
            dv=__dadd_rn(__dmul_rn(c.b,v),__dmul_rn(1.-c.b,__dmul_rn(g,g)));
            m=float(dm);v=float(dv);
        }
        float d=__fadd_rn(__fdiv_rn(__fsqrt_rn(v),f.root),f.eps);
        float increment=__fmaf_rn(f.drift,p,__fmul_rn(f.step,__fdiv_rn(m,d)));
        float candidate=__fadd_rn(p,increment);
        if constexpr(Mode>=4) {
            // TwoSum residual, then a conservative screen around the smaller adjacent gap.
            float b=__fsub_rn(candidate,p);
            float tail=__fadd_rn(__fsub_rn(p,__fsub_rn(candidate,b)),__fsub_rn(increment,b));
            float a=fabsf(candidate);
            float half=0.5f*(a-__uint_as_float(__float_as_uint(a)-1));
            float tolerance=0x1p-20f*(fabsf(increment)+2.f*fabsf(f.drift*p));
            if(Mode==5 || !(fabsf(tail)+tolerance<half && isfinite(a)
                && v>=0x1p-126f && isfinite(v) && fabsf(m)>=0x1p-126f && isfinite(m))) {
                double adaptive=__ddiv_rn(__ddiv_rn(dm,f.bc1),
                    __dadd_rn(__dsqrt_rn(__ddiv_rn(dv,f.bc2)),c.eps));
                candidate=float(__dsub_rn(p,__dmul_rn(f.lr,__dadd_rn(adaptive,__dmul_rn(p,f.wd)))));
            }
        }
        t.p[i]=candidate;
        t.m[i]=m;
        t.v[i]=v;
    }
}

extern "C" int update(Item *items,int n,const double *params,int mode,cudaStream_t stream,const float *clip){
    Coef c={params[0],params[1],params[2],params[3],params[4],params[5]};
    auto low=[](double x){return float(x-double(float(x)));};
    Terms f={params[7],params[8],params[9],params[10],float(c.a),low(c.a),float(c.b),low(c.b),float(1.-c.a),low(1.-c.a),
             float(1.-c.b),low(1.-c.b),float(params[6]),float(c.step),float(c.root),float(c.eps)};
    for(int off=0;off<n;off+=64){
        Table t;
        t.count=(n-off>64?64:n-off);
        int blocks=0;
        for(int j=0;j<t.count;j++){
            t.a[j]=items[off+j];t.a[j].start=blocks;
            blocks+=(t.a[j].n+2047)/2048;
        }
        if(!blocks)continue;
        if(mode==1)corrected<1><<<blocks,256,0,stream>>>(t,c,f,clip);
        else if(mode==2)corrected<2><<<blocks,256,0,stream>>>(t,c,f,clip);
        else if(mode==4)corrected<4><<<blocks,256,0,stream>>>(t,c,f,clip);
        else if(mode==5)corrected<5><<<blocks,256,0,stream>>>(t,c,f,clip);
        else corrected<3><<<blocks,256,0,stream>>>(t,c,f,clip);
        auto status=cudaGetLastError();
        if(status!=cudaSuccess)return status;
    }
    return 0;
}
