"""Exact row reduction order for the two calibrated width classes. Native column sums."""
from pathlib import Path
from types import MethodType
import ctypes,torch,os,subprocess,shutil,tempfile,hashlib,json

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
    global apply,metadata
    src=Path(__file__).with_name('tree.cu')
    nvcc=os.getenv('P1_NVCC') or shutil.which('nvcc') or '/usr/local/cuda-12.4/bin/nvcc'
    args=['-std=c++17','-O3','-arch=sm_86','--fmad=false','--shared','-Xcompiler=-fPIC']
    with tempfile.TemporaryDirectory() as tmp:
        obj=Path(tmp)/'tree.so'
        subprocess.run([nvcc,*args,str(src),'-o',str(obj)],check=True)
        metadata=dict(compiler=subprocess.check_output([nvcc,'--version'],text=True).strip(),flags=args,
                      source=sha(src),binary=sha(obj))
        apply=ctypes.CDLL(str(obj)).apply_row
    apply.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*6
    apply.restype=ctypes.c_int
    return metadata

def kernel(x,g,r,y=None):
    n=g.numel()
    assert x.shape[-1]==n and n in (128,4096) and x.dtype==g.dtype==torch.bfloat16
    assert x.is_contiguous() and g.is_contiguous() and x.is_cuda and x.device==g.device
    assert x.data_ptr()%8==g.data_ptr()%8==0 and r.dtype==torch.float32 and r.numel()==x.numel()//n
    out=torch.empty_like(x)
    z=None
    if y is not None:
        layout=y
        y=y.contiguous()
        assert y.shape==x.shape and y.dtype==x.dtype and y.data_ptr()%8==0
        z=torch.empty_like(x)
    ret=apply(torch.cuda.current_stream().cuda_stream,n,r.numel(),x.data_ptr(),g.data_ptr(),
              None if y is None else y.data_ptr(),out.data_ptr(),None if z is None else z.data_ptr(),r.data_ptr())
    if ret:raise RuntimeError(('row kernel',ret))
    # Column reductions in ATen inherit the input iterator order. Preserve
    # dense permutations of the cotangent even when the row work is contiguous.
    if z is not None and not layout.is_contiguous():
        z=torch.empty_like(layout).copy_(z)
    return out,z

class Row(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        r=torch.empty((*x.shape[:-1],1),device=x.device,dtype=torch.float32)
        out,_=kernel(x,w,r)
        ctx.save_for_backward(x,w,r)
        return out
    @staticmethod
    def backward(ctx,d):
        x,w,r=ctx.saved_tensors
        dx,prod=kernel(x,w,r,d)
        return dx,prod.sum_to_size(w.shape)

def install(base):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    def f(m,x):return Row.apply(x,m.weight)
    norms=[m for m in base.modules() if isinstance(m,Qwen3RMSNorm)]
    assert len(norms)==145 and all(m.variance_epsilon==1.e-6 for m in norms)
    for m in norms:m.forward=MethodType(f,m)

def local(out,inp,part):
    from stash import RankOne
    torch.manual_seed(142)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    info=build()
    data=json.loads(inp.read_text())
    mids=sorted([k for k in data if k.startswith('M')],key=lambda k:len(data[k]['ids']))[:24]
    lengths=sorted(set(len(data[k]['ids']) for k in mids+[f'S{i}' for i in range(8)]+[f'S{i}' for i in range(48,80)]))
    lengths+=[795,1142]
    rows=[]
    for t in lengths[part::3]:
        for shape in ((1,t,4096),(1,t,8,128),(1,t,32,128)):
            x,g,d=[torch.randn(size,device='cuda',dtype=torch.bfloat16) for size in (shape,shape[-1],shape)]
            x.requires_grad_()
            g.requires_grad_()
            def test(ours):
                z=Row.apply(x,g) if ours else RankOne.apply(x,g,1.e-6)
                return (z,*torch.autograd.grad(z,(x,g),d))
            ref,new=test(False),test(True)
            diff=[int((a.view(torch.int16)!=b.view(torch.int16)).sum()) for a,b in zip(ref,new)]
            gold=torch.rsqrt(x.detach().float().square().mean(-1,keepdim=True)+1.e-6)
            r=torch.empty_like(gold)
            kernel(x,g,r)
            diff.append(int((r!=gold).sum()))
            times=[]
            if t>=1200:
                for flag in [False,True]:
                    a,b=[torch.cuda.Event(enable_timing=True) for _ in (1,2)]
                    a.record()
                    for i in range(12):test(flag)
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b)/12)
            print(shape,diff,times,flush=True)
            rows.append(dict(shape=shape,diff=diff,ms=times))
    with out.open('x') as f:json.dump(dict(code=sha(Path(__file__)),inputs=sha(inp),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
            implementation=info,torch=torch.__version__,rows=rows),f,indent=2)
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'p1-frontier-20261221'))
    local(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
