"""Complete single-device P1 updates. The portable experiment directory contains six frozen predecessors."""
import os,sys,json,time,argparse,resource
from pathlib import Path
HERE=Path(__file__).resolve().parent
LAST=HERE.parent/'p1-history-20261221'
sys.path.insert(0,str(LAST))
from advance import ROOT,A,B,C,D,torch,setup,Marker,sha,digest,snapshot,write,scheduler,batch,old,Active
sys.path.insert(0,str(HERE))

def run(args):
    assert not args.out.exists() and not sys.flags.optimize
    assert sha(args.inputs)=='9c1fe340d52495f2cdc91d8d2366995a1bbb387a186ce5e0354db217c1f64c15'
    assert torch.__version__=='2.6.0+cu124' and torch.cuda.get_device_name()=='NVIDIA RTX A6000'
    import triton
    assert triton.__version__=='3.2.0'
    assert args.case in ('M','L') and args.variant in ('lattice','grid','turn','fold','full','diag','select','axes','sparse','fast')
    data=json.loads(args.inputs.read_text())
    backend='native'
    net,base,opt,info=setup('broadcast',backend,args.source)
    torch.utils.deterministic.fill_uninitialized_memory=False
    sched=scheduler(opt,9)
    torch.manual_seed(142)
    meter=Marker()
    tag=args.variant
    if args.case=='L':assert tag in ('diag','select','axes','sparse','fast')
    pool=Active(args.capacity,base.model.embed_tokens.weight)
    pool.stats_extra=[]
    kernels=[]
    from apply_state import backend as point_backend
    from point import point
    tmp=[torch.zeros(4096,dtype=torch.bfloat16,device='cuda')for _ in range(4)]
    point(*tmp,1.e-4,1,.1)
    del tmp
    def commit(o):
        meter.mark('clipped')
        ids=torch.tensor([v for r in records for v in r['ids']],device='cuda').unique()
        pool.include(ids)
        counter={'calls':0,'coordinates':0}
        pool.counter=counter
        with point_backend(counter):pool.step(o)
        kernels.append(counter)
        assert counter['coordinates']==8190735360-(151936-pool.ids.numel())*4096
        meter.mark('states_ready')
    paths=[A/k for k in ['network.py','update.py','run.py','recipe.py','restore.py']]
    paths.extend(B/k for k in ['solo.py','moments.py','tape.py'])
    paths.extend(C/k for k in ['engine.py','windows.py','triangle.py','support.py','stash.py','deferred.py','outer.py'])
    paths.extend(D/k for k in ('collect.py','blocks.py','active.py','adjoint.py'))
    paths.extend(ROOT/k for k in ('rect.py','partition.py','grouped_rows.py','treeops.py','tree.cu'))
    paths.extend(LAST/k for k in ('advance.py','point.py','apply_state.py'))
    paths.extend(HERE/k for k in ('long.py','bridge.py','lattice.py'))
    paths.extend(ROOT/k for k in ('hybrid.py','append.py'))
    import rect,treeops,bridge
    from hybrid import Suffix
    rect.install()
    compiler=treeops.build()
    treeops.install(base)
    old.window_step=commit
    recipe=Suffix(base,meter)
    if tag=='lattice':bridge.install()
    else:
        bridge.install(((64,64,8,2),)*2)
        pool.slots=5
    if tag in ('turn','fold','full','diag','select','axes','sparse','fast'):
        import rotation
        rotation.install()
        paths.append(ROOT/'rotation.py')
    if tag in ('fold','full','diag','select','axes','sparse','fast'):
        import fold
        fold.install(base,recipe,(tag!='fold' and args.case=='M') or tag=='fast')
        paths.extend(HERE/k for k in ('fold.py','pad.py','accumulate.py'))
    if tag in ('diag','select','axes','sparse','fast'):
        import diagonal
        diagonal.install()
        paths.append(HERE/'diagonal.py')
    if tag in ('select','sparse','fast'):
        import selector
        selector.install(base)
        paths.append(HERE/'selector.py')
    if tag in ('axes','sparse','fast'):
        import ordered
        ordered.install(base,recipe)
        paths.extend(HERE/k for k in ('ordered.py','project.py'))
    residual=None
    if tag=='fast':
        import fast
        residual=fast.install()
        paths.extend(HERE/k for k in ('fast.py','balance.py','residual.cu'))
    from control import choose
    paths.append(HERE/'control.py')
    step=recipe.step if args.case=='M' else old.update
    result=dict(mode='full',source=args.source,case=args.case,backend=backend,variant=tag,route='local',
        devices=os.environ['CUDA_VISIBLE_DEVICES'],inputs=sha(args.inputs),deterministic=torch.are_deterministic_algorithms_enabled(),
        allocation=os.environ['PYTORCH_CUDA_ALLOC_CONF'],fill_unused=torch.utils.deterministic.fill_uninitialized_memory,
        kernels=kernels,capacity=args.capacity,rebuild=pool.stats_extra,machine=[torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),sys.version.split()[0]],
        start=time.time(),steps=[],sources={str(p.relative_to(ROOT.parent)):sha(p) for p in paths},
        meta=info,initial=digest(net.named_parameters()),frozen_before=digest([]),stream=pool.stats)
    if compiler:result['compiler']=compiler
    if residual:result['residual']=residual
    print('initial',result['initial'],flush=True)
    try:
        for i in range(2):
            ids=choose(data,args.case,i)
            records=[data[k] for k in ids]
            if args.case=='L':assert all(sum(x!=-100 for x in d['labels'])>128 for d in records)
            meter.events.clear()
            meter.mark('start')
            row=step(net,base,opt,sched,records,True)
            row.update(ids=ids,events_ms=meter.read(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            assert all(p.grad is None for p in net.parameters())
            if args.each:
                row['checked_state']=snapshot(net,opt,sched)
                gpu=torch.cuda.get_rng_state()
                row['checked_rng']=digest(enumerate([torch.get_rng_state(),gpu,gpu]))
            result['steps'].append(row)
            print(i,row['seconds'],row['norm'],row['allocated'][0]/2**30,row['events_ms'],flush=True)
        result['state']=row['checked_state'] if args.each else snapshot(net,opt,sched)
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
    p.add_argument('--capacity',type=float,required=True)
    p.add_argument('--source',default='pretrained',choices=['init','pretrained'])
    p.add_argument('--inputs',type=Path,default=A/'inputs.json')
    p.add_argument('--each',action='store_true')
    run(p.parse_args())
