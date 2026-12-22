"""XL/2 specialization of DiT-S/8 update. One packed FP32 layout for all implementations."""
from pathlib import Path
import torch,sys,os,math,json,hashlib,time,gc
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
DIT=ROOT.parent
OLD=DIT/'official-variants-20261215'
sys.path[:0]=[str(OLD),str(DIT/'math-restart-20261216')]
from run_variant import TrainingModel
from workload import slots,params,buffers
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
VARIANT='DiT-S/8'
RATES=(8e-5,1.1e-4,3e-5,6e-5,1e-4)
CASES=[(2026,False),(2027,False),(2028,True)]
MODES=['single','foreach','fused','tiles','grid']
BLOCK=1024
M=2**20

def save(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def source():
    paths=[p for p in ROOT.glob('*.py') if p.name in ('step.py','measure.py','check.py','profile_step.py')]
    paths += [OLD/'run_variant.py',OLD/'vendor/DiT/models.py',DIT/'math-restart-20261216/workload.py',DIT/'math-restart-20261216/metrics.py']
    paths += list((OLD/'vendor/timm_package/timm').rglob('*.py'))
    return {str(p.relative_to(DIT)):sha(p) for p in sorted(paths)}

def config(engine):
    return dict(engine=engine,device=os.getenv('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        python=sys.version,tf32=torch.backends.cuda.matmul.allow_tf32,blas=os.getenv('CUBLAS_WORKSPACE_CONFIG'),
        variant=VARIANT,batch=int(os.getenv('DIT_BATCH','2')),precision=os.getenv('DIT_PRECISION','fp32'),latent=int(os.getenv('DIT_LATENT','32')),block=BLOCK,sources=source())

def model(seed):
    torch.manual_seed(seed)
    return TrainingModel(VARIANT).train()

def draws(seed,j):
    gen=torch.Generator(device='cuda').manual_seed(1977+(seed-2026)*1000+j)
    draw=lambda:torch.randn(2,4,32,32,device='cuda',generator=gen)
    cls=lambda:torch.randint(1000,(2,),device='cuda',generator=gen)
    return draw(),cls(),cls(),torch.tensor([(seed+j)%2,1-(seed+j)%2],device='cuda'),draw(),torch.tensor(RATES[j],device='cuda')

@triton.jit
def _advance(step,rate,scale,divisor,n:tl.constexpr):
    i=tl.arange(0,512)
    t=tl.load(step+i,i<n,0.)+1.
    c1=-libdevice.expm1(t*(-0.10536051565782628))
    c2=-libdevice.expm1(t*(-0.0010005003335835344))
    tl.store(step+i,t,i<n)
    tl.store(scale+i,tl.load(rate)/c1,i<n)
    tl.store(divisor+i,c2,i<n)

@triton.jit(do_not_specialize=['first'])
def _point(w,m,v,g,desc,scale,divisor,first,B:tl.constexpr):
    tile=first+tl.program_id(0)
    i=tl.load(desc+3*tile)
    base=tl.load(desc+3*tile+1)
    count=tl.load(desc+3*tile+2)
    s=tl.load(scale+i)
    c=tl.load(divisor+i)
    j=tl.arange(0,B)
    a=tl.max_contiguous(tl.multiple_of(base,16)+j,B)
    mask=j<count
    x=tl.load(w+a,mask,0.)
    d=tl.load(g+a,mask,0.)
    mm=tl.load(m+a,mask,0.)*0.9+d*0.1
    vv=tl.load(v+a,mask,0.)*0.999+d*d*0.001
    y=x-s*mm/(tl.sqrt(vv/c)+1.e-8)
    tl.store(w+a,y,mask)
    tl.store(m+a,mm,mask)
    tl.store(v+a,vv,mask)

class Update:
    def __init__(self,engine,choices=MODES):
        self.model=model(2026)
        for t in buffers(self.model).values():t.data=t.cuda()
        self.named=params(self.model)
        self.ps=list(self.named.values())
        n=len(self.ps)
        assert n>0 and all(p.is_contiguous() for p in self.ps)
        self.num=sum(p.numel() for p in self.ps)
        sizes=[((p.numel()+127)//128)*128 for p in self.ps]
        self.flat=torch.zeros((3,sum(sizes)),device='cuda')
        self.w,self.m,self.v=self.flat.unbind();self.grad=self.w[:0]
        self.steps=torch.zeros(n,device='cuda')
        self.inputs=draws(2026,0)
        self.lr=self.inputs[-1]
        self.persist={**buffers(self.model),'lr':self.lr}
        self.opt={}
        for mode in choices:
            if mode in MODES[:3]:
                self.opt[mode]=torch.optim.AdamW(self.ps,lr=self.lr,weight_decay=0.,foreach=mode=='foreach',
                    fused=mode=='fused',capturable=True)
        self.spans=[]
        desc=[]
        offset=0
        for i,(name,p) in enumerate(self.named.items()):
            num=p.numel()
            def view(x):return x[offset:offset+num].view_as(p)
            w,m,v=map(view,(self.w,self.m,self.v));g=None
            w.copy_(p.detach())
            p.data=w
            p.grad=g
            step=self.steps[i]
            for opt in self.opt.values():
                opt.state[p]=dict(exp_avg=m,exp_avg_sq=v,step=step)
            for key,t in zip(('weight','exp_avg','exp_avg_sq','optimizer_step'),(w,m,v,step)):
                self.persist[name+'.'+key]=t
            start=len(desc)
            for j in range(0,num,BLOCK):desc.append((i,offset+j,min(BLOCK,num-j)))
            self.spans.append((start,len(desc)-start))
            offset+=sizes[i]
        assert len(self.persist)==4*n+len(buffers(self.model))+1 and sum(d[2] for d in desc)==self.num
        self.ntiles=len(desc)
        if set(choices)&set(MODES[3:]):
            self.desc=torch.tensor(desc,dtype=torch.int32,device='cuda')
            self.scale=torch.empty_like(self.steps)
            self.divisor=torch.empty_like(self.steps)
        self.fn=self.objective
        if engine=='compiled':
            self.fn=torch.compile(self.objective,backend='inductor',fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
        else:assert engine=='native'
        self.graphs={}
        self.outputs={}
    def objective(self,x,t,y,drop,target):
        out=self.model(x,t,y,drop)
        return out,F.mse_loss(out,target)
    @torch.no_grad()
    def restore(self,seed,warm):
        other=model(seed)
        for k,x in buffers(other).items():self.persist[k].copy_(x)
        for i,(key,p) in enumerate(params(other).items()):
            self.persist[key+'.weight'].copy_(p)
            for slot,t in zip(('exp_avg','exp_avg_sq','optimizer_step'),slots(i,self.ps[i],warm)):
                self.persist[key+'.'+slot].copy_(t)
        self.lr.fill_(1e-4)
        self.grad.zero_()
    @torch.no_grad()
    def write(self,mode):
        if mode in self.opt:
            self.opt[mode].step()
            return
        _advance[(1,)](self.steps,self.lr,self.scale,self.divisor,len(self.ps))
        def launch(first,n):
            _point[(n,)](self.w,self.m,self.v,self.grad,self.desc,self.scale,self.divisor,first,BLOCK,num_warps=4)
        if mode=='grid':launch(0,self.ntiles)
        else:
            assert mode=='tiles'
            for first,n in self.spans:launch(first,n)
    def run(self,mode):
        self.grad.zero_()
        pred,loss=self.fn(*self.inputs[:5])
        loss.backward()
        self.write(mode)
        return pred.detach(),loss.detach()
    def prepare(self,mode,graph):
        for _ in range(3):self.run(mode)
        torch.cuda.synchronize()
        if graph:
            cg=torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg,stream=torch.cuda.current_stream()):
                outputs=self.run(mode)
            self.graphs[mode]=cg
            self.outputs[mode]=outputs
            cg.replay()
            torch.cuda.synchronize()
        assert all(p.grad is not None and p.grad.data_ptr()==self.grad.data_ptr()+p.data_ptr()-self.w.data_ptr() for p in self.ps)
    def call(self,mode,graph,data):
        for dst,x in zip(self.inputs,data,strict=True):dst.copy_(x)
        if graph:
            self.graphs[mode].replay()
            return self.outputs[mode]
        return self.run(mode)

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        u=Update(sys.argv[1])
        print('sizes',u.num,u.ntiles,len(u.persist),flush=True)
        for mode in MODES:
            u.prepare(mode,True)
            u.restore(2028,True)
            for j in range(3):out=u.call(mode,True,draws(2028,j))
            print(mode,u.steps.unique(),out[1],u.w.norm(),flush=True)
