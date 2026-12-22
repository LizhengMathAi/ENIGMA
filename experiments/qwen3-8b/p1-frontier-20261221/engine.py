"""Full-gradient and optimizer boundary measurements for the fixed Qwen3 P1 recipe."""
import os, sys, time, json, resource, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
REF = HERE.parent/'p1-20261221'
PREV = HERE.parent/'p1-stream-20261221'
sys.path[:0] = [str(REF),str(PREV)]
from run import scheduler, install, batch, digest, snapshot, write, sha, torch
from solo import build
from moments import Stream,available
from tape import Tape
import update as old

class Marker:
    def __init__(self):
        self.events = []
    def mark(self, tag):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events.append((tag,e))
    def read(self):
        torch.cuda.synchronize()
        return {k:round(self.events[0][1].elapsed_time(e),4) for k,e in self.events}

def setup(variant,backend,source):
    assert torch.cuda.device_count()==1
    torch.use_deterministic_algorithms(True)
    net,base,opt,info = build(source)
    use_cp = variant in ('selective','bounded')
    install(net,base,'full','support' if use_cp else 'joint',backend)
    if variant=='selective':
        for i,m in enumerate(base.model.layers):
            if i%4==0:
                m.gradient_checkpointing=False
    if variant in ('braid','weft','readout','edge'):
        torch.utils.deterministic.fill_uninitialized_memory=False
    if variant in ('triangle','broadcast','domain'):
        import support
        support.install(base,variant=='broadcast')
    if variant in ('rank','rankgate','triangle','broadcast'):
        import stash
        stash.install(base,variant!='rank')
    if variant in ('rank','rankgate','nofill','ribbon','triangle','broadcast','domain'):
        torch.utils.deterministic.fill_uninitialized_memory=False
    return net,base,opt,info

def only_gradients(net,base,opt,sched,rows):
    """Use the reference accumulation and clipping up to the optimizer boundary."""
    meter = Marker()
    class Stop(Exception): pass
    def stop(_):
        meter.mark('clipped')
        raise Stop
    def pre(module,inputs,kwargs):
        nonlocal i
        i+=1
        meter.mark(f'micro{i}')
    i=0
    handle=base.register_forward_pre_hook(pre,with_kwargs=True)
    orig = old.window_step
    old.window_step=stop
    meter.mark('start')
    try:
        old.update(net,base,opt,sched,rows,True)
    except Stop:
        pass
    finally:
        old.window_step=orig
        handle.remove()
    assert i==16 and not opt.state and all(p.grad is not None for p in net.parameters())
    stamps=meter.read()
    row=dict(events_ms=stamps,peak=torch.cuda.max_memory_allocated(),live=torch.cuda.memory_allocated(),
             reserved=torch.cuda.max_memory_reserved())
    print('prefix',stamps['clipped'],round(row['peak']/2**30,3),flush=True)
    opt.zero_grad(set_to_none=True)
    return row

def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('variant',choices=['joint','selective','bounded','rank','rankgate','nofill',
                   'triangle','broadcast','domain','woven','fold','plainfold','braid','weft','readout','edge'])
    p.add_argument('case',choices=['A','T','M','B'])
    p.add_argument('out',type=Path)
    p.add_argument('--backend',default='native',choices=['native','regional'])
    p.add_argument('--inputs',type=Path,default=REF/'inputs.json')
    p.add_argument('--source',default='pretrained',choices=['pretrained','init'])
    p.add_argument('--prefix',action='store_true')
    return p.parse_args()

def experiment(a):
    assert not a.out.exists() and not sys.flags.optimize
    if a.variant in ('readout','edge','braid','weft','woven'):
        assert a.case=='T'
    if a.variant in ('rank','rankgate','triangle','broadcast','domain'):
        assert a.case=='M' and a.backend=='native'
    if a.variant in ('domain','joint','nofill'):
        assert a.prefix
    if a.variant in ('readout','edge','fold','braid','plainfold'):
        import triton
        assert torch.__version__=='2.6.0+cu124' and triton.__version__=='3.2.0'
        assert torch.cuda.get_device_name()=='NVIDIA RTX A6000' and torch.cuda.get_device_capability()==(8,6)
        assert sha(a.inputs)=='9c1fe340d52495f2cdc91d8d2366995a1bbb387a186ce5e0354db217c1f64c15'
    data=json.loads(a.inputs.read_text())
    net,base,opt,info = setup(a.variant,a.backend,a.source)
    sched=scheduler(opt,0 if a.case=='A' else 9)
    torch.manual_seed(42 if a.case=='A' else 142)
    result=dict(mode='full',variant=a.variant,case=a.case,source=a.source,backend=a.backend,route='local',
        prefix=a.prefix,devices=os.environ['CUDA_VISIBLE_DEVICES'],inputs=sha(a.inputs),deterministic=True,
        machine=[torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),sys.version.split()[0]],
        allocation=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),start=time.time(),steps=[],sources={str(p.relative_to(HERE.parent)):sha(p) for p in
        [HERE/'engine.py',*[REF/k for k in ['network.py','update.py','run.py','recipe.py','restore.py']],
         *[PREV/k for k in ['solo.py','moments.py','tape.py']]]})
    result['fill_unused']=torch.utils.deterministic.fill_uninitialized_memory
    for name in ['stash.py','windows.py','support.py','triangle.py']:
        result['sources'][str((HERE/name).relative_to(HERE.parent))]=sha(HERE/name)
    if not a.prefix:
        result['meta']=info
        result['initial']=digest(net.named_parameters())
        result['frozen_before']=digest([])
        print('init',result['initial'][-1],flush=True)
        runner=configure(a,result,net,base,opt,sched)
    try:
        for i in range(2):
            ids=batch(data,a.case,i)
            rows=[data[k] for k in ids]
            if a.prefix:
                row=only_gradients(net,base,opt,sched,rows)
            else:
                row=runner(rows)
                print(i,round(row['seconds'],4),round(row['allocated'][0]/2**30,3),row['norm'],row['events_ms'],flush=True)
            row.update(ids=ids,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_free=available())
            result['steps'].append(row)
        if not a.prefix:
            result['state']=snapshot(net,opt,sched)
            gpu=torch.cuda.get_rng_state()
            result['replicated_rng']=digest(enumerate([torch.get_rng_state(),gpu,gpu]))
    except torch.cuda.OutOfMemoryError as e:
        result['oom']=dict(error=str(e),step=len(result['steps'])+1,allocated=torch.cuda.max_memory_allocated())
        print(result['oom'],flush=True)
    result['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['end']=time.time()
    write(a.out,result)

def configure(a,result,net,base,opt,sched):
    meter=Marker()
    from windows import Windows
    stage = Windows(4.65 if a.case=='M' else 12.5) if a.variant in ('rank','rankgate','ribbon','triangle','broadcast') else Stream('stripe')
    if a.variant in ('braid','weft','readout','edge'):
        stage=Windows(11.75,interleave=True)
    def finish(o):
        meter.mark('clipped')
        stage.step(o)
        meter.mark('states_ready')
    old.window_step=finish
    result['stream']=stage.stats
    step=old.update
    if a.variant in ('fold','plainfold','braid','readout','edge'):
        from deferred import Deferred
        assert (a.backend=='native')==(a.variant!='edge') and a.case in ('T','A','B')
        for name in ['deferred.py','outer.py']:
            result['sources'][str((HERE/name).relative_to(HERE.parent))]=sha(HERE/name)
        replay=Deferred(base,finish,a.case,record=a.variant!='plainfold',vocab=a.variant in ('readout','edge'),regional=a.variant=='edge')
        replay.meter=meter
        step=replay.step
        result['capture']=replay.stats
    if a.variant in ('woven','ribbon','weft'):
        replay=Tape('woven')
        replay.optimizer=finish
        step=replay.step
        result['capture']=replay.stats
    def run(rows):
        meter.events.clear()
        meter.mark('start')
        row=step(net,base,opt,sched,rows,True)
        row['events_ms']=meter.read()
        return row
    return run

if __name__=='__main__':
    experiment(arguments())
