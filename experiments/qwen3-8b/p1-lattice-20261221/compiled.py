"""Identical inductor policy on all remaining linear calls. Only for a fresh process."""
from pathlib import Path
import argparse,sys
import long
from long import A,torch,sha,write,HERE
import control,engine
import torch.nn.functional as F

def main(a):
    assert a.variant in ('selective','fast','sparse') and a.case in ('M','L')
    native=F.linear
    torch._dynamo.config.cache_size_limit=64
    torch._inductor.config.pattern_matcher=False
    def linear(x,w):
        return native(x,w)
    compiled=torch.compile(linear,dynamic=True,fullgraph=True,options={'fallback_random':True})
    calls=[]
    def select(x,w,bias=None):
        if x.ndim!=3 or w.ndim!=2 or bias is not None or x.shape[1]<512:
            return native(x,w,bias)
        calls.append((w.size(0),w.size(1)))
        return compiled(x,w)
    def record(out,result):
        from collections import Counter
        result['sources'][str(Path(__file__).resolve().relative_to(HERE.parent))]=sha(Path(__file__))
        result['sources'][str((HERE/'control.py').relative_to(HERE.parent))]=sha(HERE/'control.py')
        result['backend']='linear_inductor'
        result['compiled_calls']={str(k):v for k,v in Counter(calls).items()}
        if not result.get('oom'):assert calls and result['steps'][0]['new_graphs']>0
        write(out,result)
    plain=engine.setup
    def setup(*args):
        result=plain(*args)
        F.linear=select
        return result
    engine.setup=long.setup=setup
    control.measured=long.write=record
    a.backend='native'
    a.each=False
    try:
        if a.variant=='selective':control.main(a)
        else:long.run(a)
    finally:
        F.linear=native

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variant')
    p.add_argument('case')
    p.add_argument('out',type=Path)
    p.add_argument('--inputs',type=Path,default=A/'inputs.json')
    p.add_argument('--source',choices=['init','pretrained'],default='pretrained')
    p.add_argument('--capacity',type=float,default=3.5)
    main(p.parse_args())
