"""Regional compilation with alternating trajectory order and persistent-state checks."""
from common import *
from sums import Tree
import math
import statistics
import argparse
from functools import partial
from unittest.mock import patch
from torch._inductor import config
from torch.utils.checkpoint import CheckpointPolicy,create_selective_checkpoint_contexts
from cleared import Cleared
import plans

def lean(ctx,op,*args,**kwargs):
    saved=plans.policy('quad',ctx,op,*args,**kwargs)
    if op in (torch.ops.aten.addmm.default,torch.ops.aten.mm.default):
        x,w=args[1:3] if op==torch.ops.aten.addmm.default else args[:2]
        if w.shape[0]>2*w.shape[1] and x.shape[0]>2048:
            return CheckpointPolicy.MUST_SAVE
    return saved

def lean_context(mode):
    return create_selective_checkpoint_contexts(lean)


class Run(Job):
    def __init__(self,frames,modes):
        super().__init__(frames,[])
        self.passes={}
        original=list(self.net.blocks)
        for m in modes:
            key,_,extra=m.partition('+')
            policy,_,n=key.partition('_')
            if key not in self.regions:
                self.net.blocks=torch.nn.ModuleList(original)
                if policy=='lean':
                    with patch.object(plans,'context',lean_context):
                        plans.prepare(self.net,'quad')
                else:
                    plans.prepare(self.net,policy)
                self.regions[key]=self.net.blocks
                self.passes[key]=Tree(abs(int(n)),int(n)<0) if n and n!="pack" else None
                if n in ("2048","pack"):
                    from residue import Chains
                    self.passes[key]=Chains(pack=n=="pack")
            if extra:
                assert extra=='clear'
                self.clippers[m]=Cleared()

    def run(self,mode,case,count=2):
        rewrite=self.passes[mode.split('+')[0]]
        with config.patch(post_grad_custom_post_pass=rewrite):
            return super().run(mode,case,count)


def timing(pairs):
    result={}
    for key in pairs[0]:
        times=[statistics.mean(x['ms'] for x in pair[key]) for pair in pairs]
        med=statistics.median(times)
        result[key]=dict(ms=med,times=times,peak=max(x['peak'] for pair in pairs for x in pair[key]),
                         speed=statistics.median(b/t for b,t in zip(result.get('base',{}).get('times',times),times)))
    return result


def frozen(state,host):
    return {k:[t.cpu() if host and t.is_cuda else t.detach().clone() for t in xs] for k,xs in state.items()}


def run(args):
    if args.strict:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True)
    modes=args.modes
    path=OUT/(args.tag+'.json')
    if path.exists():
        raise FileExistsError(path)
    job=Run(args.frames,modes)
    info=dict(meta=meta(),args=vars(args),warm={},pairs=[],checks={})
    for m in modes:
        info['warm'][m]=job.run(m,'T',1)
        info['trees']={k:v.matches for k,v in job.passes.items() if v}
        save(path,info)
    for i in range(args.pairs):
        records={}
        for m in modes if i%2==0 else reversed(modes):
            records[m]=job.run(m,'T')
        info['pairs'].append(records)
        info['timing']=timing(info['pairs'])
        print('TIMING',info['timing'])
        save(path,info)
    for case in args.cases:
        checks=info['checks'][case]={}
        ref=None
        for m in modes:
            steps=job.run(m,case)
            state=job.state(case)
            if ref is None:
                ref=frozen(state,args.host)
            delta=compare(state,ref)
            checks[m]=dict(steps=steps,vs_first=delta)
            print('CHECK',case,m,[(k,v['different'],v.get('rel_l2')) for k,v in delta.items()])
            save(path,info)
        del ref
    info['done']=True
    save(path,info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('frames',type=int)
    p.add_argument('modes',nargs='+')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--host',action='store_true')
    p.add_argument('--cases',default='AB')
    p.add_argument('--pairs',type=int,default=2)
    run(p.parse_args())
