// The prior interpolation, pixel logits and local dL/dlogit stay unchanged.
#define compute previous_compute
#include "../p3-20261221/pixels.cu"
#undef compute

__device__ __forceinline__ float fold(float g, float last,int rem) {
    #pragma unroll
    for(int j=16;j;j/=2)g=__fadd_rn(g,__shfl_down_sync(0xffffffff,g,j));
    for(int k=0;k<rem;k++)g=__fadd_rn(g,__shfl_sync(0xffffffff,last,k));
    return g;
}
__global__ void rectangles(const float *__restrict__ D, const int4 *__restrict__ edges,
                           const float *__restrict__ f,float4 *__restrict__ result,
                           int p,int s,int offset,int count,int start,int end){
    int k=blockIdx.x*blockDim.y+threadIdx.y, lane=threadIdx.x;
    int b=blockIdx.y,i=start+k/p,j=k%p;
    if(i>=end)return;
    int4 a=edges[i], c=edges[j];
    float h[4]={}, tail[4]={};
    if(i!=p-2 && j!=p-2){
        // The same source rectangle fans out to the four destination corners.
        int w=c.y-c.x, n=(a.y-a.x)*w;
        for(int t=lane;t<n;t+=32){
            int y=a.x+t/w,x=c.x+t%w;
            float d=D[b*count+(y-offset)*s+x];
            float down=__fmul_rn(d,f[y]), up=__fsub_rn(d,down);
            float east=__fmul_rn(up,f[x]), diag=__fmul_rn(down,f[x]);
            float v[4]={__fsub_rn(up,east),east,__fsub_rn(down,diag),diag};
            #pragma unroll
            for(int r=0;r<4;r++){
                if(t<(n&~31))h[r]=__fadd_rn(h[r],v[r]);else tail[r]=v[r];
            }
        }
        #pragma unroll
        for(int r=0;r<4;r++)h[r]=fold(h[r],tail[r],n&31);
    }else{
        // A clipped upper endpoint spans two source rectangles. Do not
        // split this sum: its original lane order is part of the FP contract.
        #pragma unroll 1
        for(int r=0;r<4;r++){
            int u=i+(r>>1),v=j+(r&1);
            if(u>=p||v>=p)continue;
            int4 e=edges[u],l=edges[v];
            int y0=(r&2)?e.z:e.x, y1=(r&2)?e.w:e.y;
            int x0=(r&1)?l.z:l.x, x1=(r&1)?l.w:l.y;
            int w=x1-x0,n=(y1-y0)*w;
            float g=0,extra=0;
            for(int t=lane;t<n;t+=32){
                int y=y0+t/w,x=x0+t%w;
                float d=D[b*count+(y-offset)*s+x];
                float z=branch(branch(d,f[y],r&2),f[x],r&1);
                if(t<(n&~31))g=__fadd_rn(g,z);else extra=z;
            }
            h[r]=fold(g,extra,n&31);
        }
    }
    if(!lane)result[(b*p+i)*p+j]=make_float4(h[0],h[1],h[2],h[3]);
}

__global__ void finish(const float4* __restrict__ g,float* __restrict__ y,int n,int p){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n)return;
    int i=t/p%p,j=t%p;
    float a=(i&&j)?g[t-p-1].w:0.f;
    if(i)a=__fadd_rn(a,g[t-p].z);
    if(j)a=__fadd_rn(a,g[t-1].y);
    y[t]=__fadd_rn(a,g[t].x);
}

extern "C" int compute(const float* z,const int64_t* y,const float* f,const int* low,
                       const int4* r,float* loss,int* hits,float* d,float4* scratch,float* g,
                       int n,int s,int p,int off,int count,int start,int end,cudaStream_t stream){
    pixels<0><<<dim3((count+127)/128,n),128,0,stream>>>(z,y,f,low,loss,hits,d,n,s,p,off,count,1.f/(n*s*s));
    rectangles<<<dim3(((end-start)*p+7)/8,n*C),dim3(32,8),0,stream>>>(d,r,f,scratch,p,s,off,count,start,end);
    if(end==p)finish<<<(n*C*p*p+255)/256,256,0,stream>>>(scratch,g,n*C*p*p,p);
    return int(cudaGetLastError());
}
