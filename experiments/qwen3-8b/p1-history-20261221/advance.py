"""Complete single-device P1 updates. The portable experiment directory contains five frozen predecessors."""
import os,sys,json,time,argparse,resource
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'p1-contractions-20261221'
sys.path.insert(0,str(ROOT))
A,B,C=[ROOT.parent/p for p in ('p1-20261221','p1-stream-20261221','p1-frontier-20261221')]
sys.path[:0]=[str(C),str(B),str(A)]
D=ROOT.parent/'p1-segments-20261221'
sys.path.insert(0,str(D))
from engine import torch,setup,Marker,sha,digest,snapshot,write,scheduler,batch,old
from active import Active

def run(args):
    assert not args.out.exists() and not sys.flags.optimize
    assert sha(args.inputs)=='9c1fe340d52495f2cdc91d8d2366995a1bbb387a186ce5e0354db217c1f64c15'
    assert torch.__version__=='2.6.0+cu124' and torch.cuda.get_device_name()=='NVIDIA RTX A6000'
    import triton
    assert triton.__version__=='3.2.0'
    assert args.case in ('T','B','M')
    data=json.loads(args.inputs.read_text())
    backend='native'
    net,base,opt,info=setup('broadcast' if args.case=='M' else 'joint',backend,args.source)
    torch.utils.deterministic.fill_uninitialized_memory=False
    sched=scheduler(opt,9)
    torch.manual_seed(142)
    meter=Marker()
    tag=args.variant
    pool=Active(args.capacity,base.model.embed_tokens.weight)
    if tag in ('lean','fuse','recycle'):
        from route import Route
        pool=Route(args.capacity,base.model.embed_tokens.weight,args.slots,tag in ('fuse','recycle'))
        if tag=='recycle':pool.retain=args.retain
    pool.stats_extra=[]
    kernels=[]
    fast=tag in ('point','stream','lean','fuse','recycle')
    if fast:
        from apply_state import backend as point_backend
        from point import point
        tmp=[torch.zeros(4096,dtype=torch.bfloat16,device='cuda')for _ in range(4)]
        point(*tmp,1.e-4,1,.1)
        del tmp
    def commit(o):
        meter.mark('clipped')
        if tag!='recycle':
            ids=torch.tensor([v for r in records for v in r['ids']],device='cuda').unique()
            pool.include(ids)
        if fast:
            counter={'calls':0,'coordinates':0}
            pool.counter=counter
            with point_backend(counter):pool.step(o)
            kernels.append(counter)
            assert counter['coordinates']==8190735360-(151936-pool.ids.numel())*4096
        else:pool.step(o)
        meter.mark('states_ready')
    paths=[A/k for k in ['network.py','update.py','run.py','recipe.py','restore.py']]
    paths.extend(B/k for k in ['solo.py','moments.py','tape.py'])
    paths.extend(C/k for k in ['engine.py','windows.py','triangle.py','support.py','stash.py','deferred.py','outer.py'])
    paths.extend(D/k for k in ('collect.py','blocks.py','active.py','adjoint.py'))
    paths.extend(ROOT/k for k in ('rect.py','partition.py','grouped_rows.py','treeops.py','tree.cu'))
    paths.append(HERE/'advance.py')
    if fast:paths.extend(HERE/k for k in ('point.py','apply_state.py'))
    import rect,treeops
    from grouped_rows import Rows
    rect.install()
    compiler=treeops.build()
    treeops.install(base)
    if args.case=='M':
        assert tag=='point'
        from hybrid import Suffix
        paths.extend(ROOT/k for k in ('hybrid.py','append.py'))
        old.window_step=commit
        recipe=Suffix(base,meter)
    elif tag in ('rect','point'):
        recipe=Rows(base,commit,meter,True,True)
    elif tag in ('remat','stream','lean','fuse','recycle'):
        if tag in ('lean','fuse','recycle'):paths.extend(HERE/k for k in ('route.py','joint.py'))
        from remat import Rebuild
        paths.append(HERE/'remat.py')
        recipe=Rebuild(base,commit,meter,pool,args.keep)
    else:raise ValueError(tag)
    step=recipe.step
    result=dict(mode='full',source=args.source,case=args.case,backend=backend,variant=tag,route='local',
        devices=os.environ['CUDA_VISIBLE_DEVICES'],inputs=sha(args.inputs),deterministic=torch.are_deterministic_algorithms_enabled(),
        allocation=os.environ['PYTORCH_CUDA_ALLOC_CONF'],fill_unused=torch.utils.deterministic.fill_uninitialized_memory,
        retain=args.retain if tag=='recycle' else None,kernels=kernels,capacity=args.capacity,keep=args.keep,rebuild=pool.stats_extra,machine=[torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),sys.version.split()[0]],
        start=time.time(),steps=[],sources={str(p.relative_to(ROOT.parent)):sha(p) for p in paths},
        meta=info,initial=digest(net.named_parameters()),frozen_before=digest([]),stream=pool.stats)
    if compiler:result['compiler']=compiler
    print('initial',result['initial'],flush=True)
    try:
        for i in range(2):
            ids=batch(data,args.case,i)
            records=[data[k] for k in ids]
            meter.events.clear()
            meter.mark('start')
            row=step(net,base,opt,sched,records,True)
            row.update(ids=ids,events_ms=meter.read(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            result['steps'].append(row)
            print(i,row['seconds'],row['norm'],row['allocated'][0]/2**30,row['events_ms'],flush=True)
        result['state']=snapshot(net,opt,sched)
        gpu=torch.cuda.get_rng_state()
        result['replicated_rng']=digest(enumerate([torch.get_rng_state(),gpu,gpu]))
    except torch.cuda.OutOfMemoryError as e:
        result['oom']=dict(error=str(e),step=len(result['steps'])+1,allocated=torch.cuda.max_memory_allocated())
        print(result['oom'],flush=True)
    result.update(rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,end=time.time())
    write(args.out,result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variant')
    p.add_argument('case')
    p.add_argument('out',type=Path)
    p.add_argument('--retain',type=int,default=16)
    p.add_argument('--slots',type=int,default=6)
    p.add_argument('--keep',type=int,default=8)
    p.add_argument('--capacity',type=float,required=True)
    p.add_argument('--source',default='pretrained',choices=['init','pretrained'])
    p.add_argument('--inputs',type=Path,default=A/'inputs.json')
    run(p.parse_args())
