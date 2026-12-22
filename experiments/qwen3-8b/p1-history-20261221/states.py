"""Independent, untimed validation. Observe the complete state after *each* update."""
from advance import torch,sys,Path,scheduler,old,setup,digest,snapshot,write,sha,batch,json,os,Marker,A,B,C,D,ROOT,HERE

def check(tag,src,out):
    data=json.loads(src.read_text())
    torch.use_deterministic_algorithms(True)
    compiler=None
    kernels=[]
    if tag=='stock':
        from network import build
        net,base,opt,meta=build('full','init')
        compact=old.install(net,base,'full','stock','native')
        assert not compact
        step=old.update
    else:
        assert tag in ('fuse','recycle')
        from route import Route
        from remat import Rebuild
        from apply_state import backend
        import rect,treeops
        net,base,opt,meta=setup('joint','native','init')
        torch.utils.deterministic.fill_uninitialized_memory=False
        compact=True
        rect.install()
        compiler=treeops.build()
        treeops.install(base)
        pool=Route(20.75,base.model.embed_tokens.weight,6,True)
        pool.stats_extra=[]
        if tag=='recycle':pool.retain=16
        def commit(o):
            ids=torch.tensor([v for r in rows for v in r['ids']],device='cuda').unique()
            if tag=='fuse':pool.include(ids)
            pool.counter={'calls':0,'coordinates':0}
            with backend(pool.counter):pool.step(o)
            assert pool.counter['coordinates']==8190735360-(151936-pool.ids.numel())*4096
            kernels.append(pool.counter)
        step=Rebuild(base,commit,Marker(),pool,32).step
    sch=scheduler(opt,9)
    torch.manual_seed(142)
    initial=digest(net.named_parameters())
    checks=[]
    for i in range(2):
        ids=batch(data,'B',i)
        rows=[data[k] for k in ids]
        r=step(net,base,opt,sch,rows,compact)
        assert all(p.grad is None for p in net.parameters())
        s=snapshot(net,opt,sch)
        gpu=torch.cuda.get_rng_state()
        replica=digest(enumerate([torch.get_rng_state(),gpu,gpu]))
        checks.append(dict(ids=ids,state=s,replica=replica,**{k:r[k] for k in ('losses','norm','lr','next_lr','supervised','input_tokens')}))
        print(tag,i,s['weights'],s['exp_avg'],s['exp_avg_sq'],flush=True)
    paths=[A,B,C,D,ROOT,HERE]
    files={str(p.relative_to(HERE.parent)):sha(p) for d in paths for p in d.iterdir()
           if p.suffix in ('.py','.cu') and p.stem not in ('audit6','replay6')}
    write(out,dict(code=sha(Path(__file__)),tag=tag,inputs=sha(src),initial=initial,checks=checks,kernels=kernels,
        devices=os.environ['CUDA_VISIBLE_DEVICES'],sources=files,compiler=compiler))
if __name__=='__main__':check(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
