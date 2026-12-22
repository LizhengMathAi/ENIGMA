"""Physical-batch capacity and steady-state throughput, one complete update at a time."""
import argparse,json,os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'p0-adjoint-20261221'
sys.path.insert(0,str(PREVIOUS))
import route
from batch import torch,Run,Video,Feed,load,init,one,check,OUT,save,digest,stats
from frontier import Frontier
from torch._inductor.custom_graph_pass import CustomGraphPass

class Clips(Video):
    def __init__(self,case,b):
        Feed.__init__(self,49,case)
        assert 1<=b<=32
        self.b=b
        order={'T':[0,1,2,3,4,5],'A':[3,4,5,0,1,2],'B':[5,3,4,2,0,1]}[case]
        self.ids=[[(order[(i+j)%6]) for j in range(b)] for i in range(2)]
        self.rows=[]
        data=[load(49,j) for j in range(6)]
        ctx=[load('text',j)['text'] for j in range(6)]
        for ids in self.ids:
            fields={}
            for k,x in data[0].items():
                if k=='latents':
                    fields[k]=torch.cat([data[j][k] for j in ids])
                else:
                    assert all(torch.equal(d[k],x) for d in data)
                    fields[k]=x
            self.rows.append((fields,torch.cat([ctx[j] for j in ids])))

# Identical lowering and custom op to the smaller study, with a larger batch guard.
class Large(CustomGraphPass):
    def uuid(self):
        return digest(HERE/'capacity.py'),route.Route().uuid()
    def __call__(self,graph):
        for node in list(graph.nodes):
            if node.target!=torch.ops.aten._scaled_dot_product_flash_attention_backward.default:
                continue
            d,q,k,v,o,l,cq,ck,m,r,p,causal,s,t=node.args
            scale=node.kwargs.get('scale',None)
            if cq is not None or ck is not None or p or causal or m!=20280 or r!=m:
                continue
            if scale is not None and abs(scale-128**-.5)>1e-15:
                continue
            x=q.meta['val']
            if x.ndim!=4 or x.shape[1:]!=(12,m,128) or not 1<=x.shape[0]<=32:
                continue
            assert all(a.meta['val'].dtype==torch.bfloat16 and a.meta['val'].shape==x.shape for a in (d,q,k,v,o))
            assert l.meta['val'].dtype==torch.float32 and l.meta['val'].shape==x.shape[:-1]
            assert all(y.transpose(1,2).is_contiguous() for y in node.meta['val'])
            node.target=torch.ops.wanp0.adjoint.default
            node.args=(d,q,k,v,o,l)
            node.kwargs={}
        graph.lint()

def run(a):
    out=OUT/(a.tag+'.json')
    assert not out.exists()
    info=init(True,0)
    props=torch.cuda.get_device_properties(0)
    assert props.multi_processor_count==84 and torch.cuda.device_count()==1
    info.update(args=vars(a),source_file=digest(Path(__file__)),total=props.total_memory,
                free_at_start=torch.cuda.mem_get_info()[0],runs=[],checks={})
    save(out,info)
    policy='quad' if a.mode=='quad' else 'base'
    job=Run(49,[policy])
    ps=job.ps
    if a.mode!='base':
        job.passes[policy]=Large()
    # Populate every state tensor before the first step, so there is no lazy-state advantage.
    if a.storage in ('resident','prefix','ahead'):
        for par in ps:
            job.opt.state[par].update(step=torch.zeros((),device='cpu'),exp_avg=torch.zeros_like(par),
                                      exp_avg_sq=torch.zeros_like(par))
    assert a.arrays*a.batch*20280*1536*2 < 31*2**30
    owner=None if a.storage=='resident' else Frontier(ps,job.opt,a.storage,a.arrays)
    try:
        for case in a.cases:
            job.feeds[case]=Clips(case,a.batch)
            feed=job.reset(policy,case)
            data=dict(case=case,ids=feed.ids,seed=feed.seed,steps=[])
            info['runs'].append(data)
            for i in range(a.steps):
                before=route._calls
                start=time.time()
                record=one(job,feed,i,policy,owner)
                record.update(adjoints=route._calls-before,begin_utc=start,end_utc=time.time(),
                              videos_per_sec=a.batch/record['seconds'])
                assert record['adjoints']==(0 if a.mode=='base' else 30)
                data['steps'].append(record)
                save(out,info)
            if a.write:
                state=job.state(case)
                path=Path(a.write)/(a.tag+'.pt')
                assert not path.exists()
                torch.save(state,path)
                info['sha256']=digest(path)
                del state
            if a.reference:
                name=a.reference+case
                ref=json.loads((OUT/(name+'.json')).read_text())
                orig,=ref['runs']
                assert ref['done'] and ref['args']['batch']==a.batch and ref['args']['steps']==a.steps
                assert orig['seed']==feed.seed and orig['ids']==feed.ids
                delta=check(job.state(case),Path(a.read)/(name+'.pt'),ref['sha256'])
                same=all(s[k]==t[k] for s,t in zip(orig['steps'],data['steps']) for k in ('loss','sigma','norm','lr','next_lr'))
                info['checks'][case]=dict(delta=delta,observables=same,reference=name)
                print('compared',case,same,{k:y['different'] for k,y in delta.items()},flush=True)
                save(out,info)
        info['done']=True
    except torch.cuda.OutOfMemoryError as e:
        info.update(oom=str(e),failure=stats(),done=False)
        print('OOM',e,flush=True)
    save(out,info)
    assert all(v['observables'] and not any(t['different'] for t in v['delta'].values()) for v in info['checks'].values())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('batch',type=int)
    p.add_argument('mode',choices=['base','quad','recompute'])
    p.add_argument('--storage',default='resident')
    p.add_argument('--arrays',type=int,default=0)
    p.add_argument('--cases',default='T')
    p.add_argument('--steps',type=int,choices=[1,2],default=2)
    p.add_argument('--write')
    p.add_argument('--read')
    p.add_argument('--reference')
    a=p.parse_args()
    assert not a.write or len(a.cases)==1
    run(a)
