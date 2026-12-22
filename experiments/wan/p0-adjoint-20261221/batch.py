"""Physical 49-frame minibatches. Exactly one clip, AdamW and scheduler advance per whole batch."""
import sys,os,time,resource,statistics,json,argparse
from contextlib import nullcontext
from pathlib import Path
ROOT=Path(__file__).resolve().parent
THIRD=ROOT.parent/'p0-partition-20261221'
sys.path.insert(0,str(THIRD))
from stream import Parcels
from common import torch,model,optimizer,OUT,digest,save,meta,snapshot,compare
from update import Feed,objective,clip,wan,sampling,load
from trial import Run,config

def init(strict,cap):
    if strict:
        assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        torch.use_deterministic_algorithms(True)
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap*2**30/torch.cuda.get_device_properties(0).total_memory)
    return dict(meta=meta(),source={p.name:digest(p) for p in ROOT.glob('*.py')},
                third=digest(THIRD/'SHA256SUMS'),limit_GiB=cap,
                allocator=os.getenv('PYTORCH_CUDA_ALLOC_CONF'))

class Video(Feed):
    def __init__(self,case,b):
        super().__init__(49,case)
        assert 1<=b<=6
        self.b=b
        self.ids=[x[:b] for x in {'T':[[0,1,2,3,4,5],[1,2,0,4,5,3]],
                                 'A':[[3,4,5,0,1,2],[4,5,3,1,2,0]],
                                 'B':[[5,3,4,2,0,1],[3,5,4,0,2,1]]}[case]]
        self.rows=[]
        for ids in self.ids:
            data=[load(49,i) for i in ids]
            fields={}
            for k,x in data[0].items():
                if k=='latents':
                    fields[k]=torch.cat([d[k] for d in data])
                else:
                    assert all(torch.equal(d[k],x) for d in data)
                    fields[k]=x
            self.rows.append((fields,torch.cat([load('text',i)['text'] for i in ids])))

    def forward(self,index,net):
        fields,ctx=self.rows[index]
        cond={'encoder_hidden_states':ctx.to('cuda',torch.bfloat16).contiguous()}
        lat={k:x.to('cuda',torch.bfloat16).contiguous() for k,x in fields.items()}
        sigma=sampling.prepare_sigmas(self.scheduler,self.sigmas,self.b,1000,'logit_normal',
                  device=torch.device('cuda'),generator=self.g).view(self.b,1,1,1,1)
        pred,tgt,s=wan.forward(wan,net,cond,lat,sigma,generator=self.g)
        weights=sampling.prepare_loss_weights(self.scheduler,sigmas=s,flow_weighting_scheme='logit_normal')
        assert pred.shape==tgt.shape==(self.b,16,13,60,104) and s.shape[0]==self.b
        return pred,tgt,weights,s

def update(net,ps,opt,lr,feed,index,owner=None):
    rate=opt.param_groups[0]['lr']
    pred,tgt,w,s=feed.forward(index,net)
    loss=objective(pred,tgt,w)
    loss.backward()
    if owner is None:
        total=clip.clip_grad_norm_(ps,1.,foreach=True)
        opt.step()
    else:
        total=owner.advance(ps,opt)
    lr.step()
    opt.zero_grad(set_to_none=True)
    return dict(loss=float(loss.detach()),sigma=s.flatten().tolist(),norm=float(total),lr=rate,next_lr=lr.get_last_lr()[0])

def stats():
    return dict(peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                retries=torch.cuda.memory_stats()['num_alloc_retries'],
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)

def one(job,feed,i,mode,owner):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with config.patch(post_grad_custom_post_pass=job.passes[mode]):
        with owner.context() if owner else nullcontext():
            r=update(job.net,job.ps,job.opt,job.lr,feed,i,owner)
    torch.cuda.synchronize()
    r.update(seconds=time.perf_counter()-start,**stats())
    if owner:
        r.update(owner.report())
    print(mode,feed.b,i,round(r['seconds'],3),round(r['peak']/2**30,3),round(r['reserved']/2**30,3),r['loss'],r['norm'],flush=True)
    return r

def check(state,path,sha):
    assert digest(path)==sha
    ref=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    class Stage(list):
        def __iter__(self):
            return (x.cuda() for x in super().__iter__())
    return compare({k:Stage(v) if k in ('m','v') else v for k,v in state.items()},ref)

def single(a):
    path=OUT/(a.tag+'.json')
    assert not path.exists()
    info=init(a.strict,a.cap)
    info.update(args=vars(a),runs=[],checks={})
    save(path,info)
    try:
        job=Run(49,[a.mode])
        owner=None
        if a.storage!='resident':
            from frontier import Frontier
            owner=Frontier(job.ps,job.opt,a.storage,a.keep)
        def play(case,count):
            job.feeds[case]=Video(case,a.batch)
            feed=job.reset(a.mode,case)
            row=dict(case=case,frames=49,batch=a.batch,ids=feed.ids[:count],seed=feed.seed,steps=[])
            info['runs'].append(row)
            for i in range(count):
                row['steps'].append(one(job,feed,i,a.mode,owner))
                save(path,info)
            return row
        if a.pairs:
            play('T',1)
            obs=[play('T',2) for _ in range(a.pairs)]
            sec=[statistics.mean(x['seconds'] for x in y['steps']) for y in obs]
            info['timing']=dict(seconds=sec,median=statistics.median(sec),throughput=a.batch/statistics.median(sec))
        for c in a.cases:
            row=play(c,2)
            state=job.state(c)
            if a.write:
                file=Path(a.write)/(a.tag+'.pt')
                assert not file.exists()
                file.parent.mkdir(exist_ok=True,parents=True)
                torch.save(state,file)
                info['sha256']=digest(file)
            if a.read:
                label=a.prefix+c
                doc=json.loads((OUT/(label+'.json')).read_text())
                assert doc['done'] and doc['args']['strict']==a.strict
                if a.prefix=='ref':
                    assert a.batch==1 and doc['args']['case']==c
                    ref={'steps':[dict(x,sigma=[x['sigma']]) for x in doc['steps']]}
                    label_file=c
                else:
                    assert doc['args']['batch']==a.batch and doc['args']['cases']==c
                    ref=doc['runs'][-1]
                    assert ref['ids']==row['ids'] and ref['seed']==row['seed']
                    label_file=label
                delta=check(state,Path(a.read)/(label_file+'.pt'),doc['sha256'])
                same=all(x[k]==y[k] for x,y in zip(row['steps'],ref['steps']) for k in ['loss','norm','lr','next_lr','sigma'])
                info['checks'][c]=dict(delta=delta,observables=same,reference=label)
                print('compare',c,same,{k:t['different'] for k,t in delta.items()},flush=True)
            del state
            save(path,info)
        info['done']=True
    except torch.cuda.OutOfMemoryError as err:
        info.update(oom=str(err),failure=stats())
        print('OOM',err,flush=True)
        save(path,info)
        if not a.allow_oom:
            raise
    save(path,info)
    if a.strict and a.read:
        assert all(y['observables'] and not any(t['different'] for t in y['delta'].values()) for y in info['checks'].values())

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('batch',type=int)
    p.add_argument('mode')
    p.add_argument('--storage',default='resident')
    p.add_argument('--keep',type=int,default=0)
    p.add_argument('--cap',type=float,default=0)
    p.add_argument('--cases',default='')
    p.add_argument('--pairs',type=int,default=0)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--allow-oom',action='store_true')
    p.add_argument('--read')
    p.add_argument('--prefix',default='b2ref')
    p.add_argument('--write')
    a=p.parse_args()
    assert a.pairs or a.cases
    assert not a.write or len(a.cases)==1
    single(a)

if __name__=='__main__':
    cli()
