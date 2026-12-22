"""Alternate two short trajectories on the same device, verify fresh held-out states."""
import argparse
import math
import statistics
import os
import time
import json
from pathlib import Path
import torch
from plans import prepare
from update import model, Feed, optimizer, step, snapshot, RUN, REF, digest, save, ROOT


def compare(current, reference):
    result={}
    assert current.keys()==reference.keys()
    for key,ts in current.items():
        rs=reference[key]
        assert len(ts)==len(rs)
        if key not in ('W','m','v','buffers'):
            assert all(torch.equal(x.cpu(),y.cpu()) for x,y in zip(ts,rs))
            result[key]=dict(tensors=len(ts),different=0)
            continue
        rows=[]
        for x,y in zip(ts,rs):
            assert x.dtype==y.dtype and x.shape==y.shape
            y=y.to(x.device)
            error=x.double()-y.double()
            rows.append(torch.stack([(x!=y).sum(),error.abs().max(),error.square().sum(),y.double().square().sum()]))
        z=torch.stack(rows).cpu()
        assert torch.isfinite(z).all()
        result[key]=dict(tensors=len(ts),elements=sum(x.numel() for x in ts),
            different=int(z[:,0].sum()),max_abs=float(z[:,1].max()),worst_index=int(z[:,1].argmax()),
            rel_l2=math.sqrt(float(z[:,2].sum())/max(float(z[:,3].sum()),1e-100)))
    return result


class Job:
    def __init__(self,frames,modes):
        self.frames=frames
        self.net=model()
        self.ps=list(self.net.parameters())
        blocks=list(self.net.blocks)
        self.regions={}
        self.clippers={}
        self.initial=[p.detach().cpu() for p in self.ps]
        for mode in modes:
            main,_,extra=mode.partition('+')
            if main not in self.regions:
                self.net.blocks=torch.nn.ModuleList(blocks)
                prepare(self.net,main)
                self.regions[main]=self.net.blocks
            if extra=='clear':
                from cleared import Cleared
                self.clippers[mode]=Cleared()
            elif extra:
                from squares import FlatClip
                self.clippers[mode]=FlatClip(extra)
        self.feeds={k:Feed(frames,k) for k in ['T','A','B']}
        self.opt,self.lr=optimizer(self.ps,0)

    def reset(self,mode,case):
        self.net.blocks=self.regions[mode.split('+')[0]]
        assert all(p is q for p,q in zip(self.ps,self.net.parameters()))
        feed=self.feeds[case]
        feed.reset()
        with torch.no_grad():
            for p,init in zip(self.ps,self.initial):
                p.copy_(init)
                assert p.grad is None
            for st in self.opt.state.values():
                for t in st.values():
                    t.zero_()
        self.opt.param_groups[0]['lr']=5e-5
        self.lr=torch.optim.lr_scheduler.LambdaLR(self.opt,lr_lambda=self.lr.lr_lambdas[0])
        if feed.offset:
            self.lr.last_epoch=feed.offset
            self.lr._last_lr=[5e-5*self.lr.lr_lambdas[0](feed.offset)]
            self.opt.param_groups[0]['lr']=self.lr._last_lr[0]
        return feed

    def run(self,mode,case,count=2):
        feed=self.reset(mode,case)
        records=[]
        for i in range(count):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
            row=step(self.net,self.ps,self.opt,self.lr,feed,i,self.clippers.get(mode))
            torch.cuda.synchronize()
            row.update(ms=1000*(time.perf_counter()-begin),peak=torch.cuda.max_memory_allocated())
            records.append(row)
        print(mode,case,[(round(r['ms'],2),round(r['peak']/2**30,3),r['loss'],r['norm']) for r in records])
        return records

    def state(self,case):
        return snapshot(self.net,self.opt,self.lr,self.feeds[case])


def run(args):
    modes=['base']+args.modes
    path=RUN/f'{args.label}-{args.frames}.json'
    if path.exists():
        raise FileExistsError(path)
    report=dict(args=vars(args),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),name=torch.cuda.get_device_name(),
                torch=torch.__version__,sources={p.name:digest(p) for p in ROOT.glob('*.py')},
                warmup={},pairs=[],validation={})
    job=Job(args.frames,modes)
    for mode in modes:
        report['warmup'][mode]=job.run(mode,'T',1)
        save(path,report)
    for i in range(args.pairs):
        pair={}
        for mode in modes if i%2==0 else reversed(modes):
            pair[mode]=job.run(mode,'T')
        report['pairs'].append(pair)
        save(path,report)
    if args.pairs:
        report['timing']={}
        for mode in modes:
            times=[statistics.mean(r['ms'] for r in pair[mode]) for pair in report['pairs']]
            base=report['timing'].get('base',{}).get('times',times)
            report['timing'][mode]=dict(times=times,median_ms=statistics.median(times),
                median_speedup=statistics.median(a/b for a,b in zip(base,times)),
                peak=max(r['peak'] for pair in report['pairs'] for r in pair[mode]))
        print(report['timing'])
        save(path,report)
    for case in args.cases:
        row=report['validation'][case]={}
        ref=REF/f'{args.frames}-{case}.pt'
        source=json.loads((RUN/f'ref-{args.frames}-{case}.json').read_text())
        assert digest(ref)==source['sha256']
        eager=torch.load(ref,weights_only=True,map_location='cpu',mmap=True)
        base=None
        for mode in modes:
            records=job.run(mode,case)
            state=job.state(case)
            cmp=dict(steps=records,eager=compare(state,eager))
            if mode=='base':
                base={k:[t.cpu().clone() if not t.is_cuda else t.cpu() for t in ts] for k,ts in state.items()}
            else:
                cmp['base']=compare(state,base)
            row[mode]=cmp
            print('check',mode,case,cmp.get('base',cmp['eager']))
            save(path,report)
        del base,eager
    report['done']=True
    save(path,report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('frames',type=int)
    p.add_argument('modes',nargs='+')
    p.add_argument('--pairs',type=int,default=3)
    p.add_argument('--cases',default='A')
    p.add_argument('--label',default='paired')
    run(p.parse_args())
