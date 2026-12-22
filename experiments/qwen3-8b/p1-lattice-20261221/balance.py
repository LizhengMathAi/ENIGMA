"""Issue the longer triangular sums first. Keep the two eight-wide partial chains exactly."""
import ctypes,os,shutil,tempfile,subprocess,torch
from pathlib import Path
from pad import sha

def build():
    global routine
    src=Path(__file__).with_name('residual.cu')
    nvcc=os.getenv('P1_NVCC') or shutil.which('nvcc') or '/usr/local/cuda-12.4/bin/nvcc'
    flags=['-std=c++17','-O3','-arch=sm_86','--shared','-Xcompiler=-fPIC']
    with tempfile.TemporaryDirectory()as tmp:
        obj=Path(tmp)/'residual.so'
        subprocess.run([nvcc,*flags,str(src),'-o',str(obj)],check=True)
        meta=dict(compiler=subprocess.check_output([nvcc,'--version'],text=True).strip(),flags=flags,source=sha(src),binary=sha(obj))
        routine=ctypes.CDLL(str(obj)).apply
    routine.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*7
    routine.restype=ctypes.c_int
    return meta

def delta(o,g,d,t):
    strides=(*o.stride()[:3],*g.stride()[:3])
    assert all(k%8==0 for k in strides) and o.data_ptr()%16==g.data_ptr()%16==0
    ret=routine(torch.cuda.current_stream().cuda_stream,o.data_ptr(),g.data_ptr(),d.data_ptr(),t,*(k//8 for k in strides))
    if ret:raise RuntimeError(('residual',ret))

def check(dst,inp,i):
    from lattice import base,sample,diff,sweep
    from pad import start,time_ms,json
    import balance
    compiler=balance.build()
    start(131)
    data=json.loads(inp.read_text())
    rows=[]
    for t in sorted(set(len(d['ids'])for k,d in data.items()if k.startswith('M')))[i-1::3]:
        u=sample(t)
        gold=base(*u)
        def call(fast):return sweep(*u[:6],config=((64,64,8,2),)*2,order=fast)
        y=call(True)
        row=dict(t=t,diff=diff(gold,y),ms=[time_ms(lambda:call(flag),15)for flag in (False,True)])
        print(t,row,flush=True)
        rows.append(row)
    with dst.open('x')as f:json.dump(dict(sources={k:sha(Path(__file__).with_name(k))for k in ('balance.py','lattice.py','pad.py')},
        inputs=sha(inp),compiler=compiler,gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,rows=rows),f,indent=1)
if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
