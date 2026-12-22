"""Fresh complete updates. Use the pinned P1 reference in the same distribution."""
import sys, os, argparse, time, json, resource, platform
from pathlib import Path
HERE = Path(__file__).resolve().parent
REF = HERE.parent/'p1-20261221'
sys.path.insert(0, str(REF))
from run import build, scheduler, install, digest, snapshot, batch, sha, write, torch
import update as old


def trial(a):
    assert not a.out.exists() and not sys.flags.optimize
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    files = [REF/k for k in ('network.py','recipe.py','restore.py','run.py','update.py')]
    files.append(HERE/'trial.py')
    data = json.loads(a.inputs.read_text())
    select = batch
    if a.case in ('R','D') or a.variant == 'cut':
        from boundary import paired
        files.append(HERE/'boundary.py')
        if a.case in ('R','D'):
            select = paired
    solo = a.mode == 'full' and torch.cuda.device_count() == 1
    if solo:
        import solo as single
        files.append(HERE/'solo.py')
        net, base, opt, info = single.build(a.source)
    else:
        net, base, opt, info = build(a.mode, a.source)
    print(a.mode, a.variant, a.source, info['updated'], flush=True)
    sched = scheduler(opt, 0 if a.case == 'A' else 9)
    variant = a.variant
    extra = {}
    if variant in ('spill','stripe','woven','bounded','selective'):
        assert solo
        files.append(HERE/'moments.py')
        from moments import Stream
        stage = Stream('spill' if variant == 'spill' else 'stripe')
        old.window_step = stage.step
        extra['stream'] = stage.stats
        if variant != 'woven':
            variant = 'support' if variant in ('bounded','selective') else 'joint'
    if variant in ('tape','slice','factor','woven','cut'):
        assert (a.mode == 'full') == (variant == 'woven')
        files.append(HERE/'tape.py')
        from tape import Tape
        replay = Tape(a.variant)
        extra['capture'] = replay.stats
        variant = {'factor':'right', 'woven':'joint'}.get(a.variant, 'retain')
        if solo:
            replay.optimizer = stage.step
        step = replay.step
    else:
        step = old.update
    if variant in ('thin','thinplain','thinhalf','thinlow'):
        assert a.mode == 'lora' and a.backend in ('native','regional')
        files.append(HERE/'diagonal.py')
        import diagonal
        variant = {'thin':'cache','thinplain':'retain'}.get(variant,'replay')
    if variant in ('thinfast','thinbase'):
        assert a.backend == 'script'
        variant = 'stock' if variant == 'thinbase' else 'retain'
    scripted = a.backend == 'script'
    compact = install(net, base, a.mode, variant, 'native' if scripted else a.backend)
    if a.variant == 'selective':
        # Keep every fourth recurrence, reuse the stock reentrant rule elsewhere.
        for i,layer in enumerate(base.model.layers):
            assert layer.gradient_checkpointing
            if i % 4 == 0:
                layer.gradient_checkpointing = False
    if a.variant in ('thin','thinplain','thinhalf','thinlow'):
        diagonal.apply(net)
        if a.variant == 'thinhalf':
            for i,layer in enumerate(base.model.layers):
                assert layer.gradient_checkpointing
                if i % 2 == 0:
                    layer.gradient_checkpointing = False
    if scripted:
        assert a.mode == 'lora' and a.variant in ('stock','retain','thinfast','thinbase')
        files.append(HERE/'recur.py')
        import recur
        recur.apply(base,a.variant.startswith('thin'))
    torch.manual_seed(42 if a.case == 'A' else 142)
    result = dict(mode=a.mode, source=a.source, backend=a.backend, variant=a.variant, case=a.case,
                  sources={str(p.relative_to(HERE.parent)):sha(p) for p in files},
                  inputs=sha(a.inputs), devices=os.environ['CUDA_VISIBLE_DEVICES'], meta=info,
                  route='local' if solo or a.mode == 'lora' else os.environ.get('P1_ROUTE','host'),
                  machine=[torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),platform.python_version()],
                  deterministic=torch.are_deterministic_algorithms_enabled(), start=time.time(), steps=[], **extra)
    result['initial'] = digest(net.named_parameters())
    result['frozen_before'] = digest((n,p) for n,p in net.named_parameters() if not p.requires_grad)
    print('init', result['initial'][-1], flush=True)
    try:
        for i in range(2):
            ids = select(data, a.case, i)
            row = step(net, base, opt, sched, [data[k] for k in ids], compact)
            row.update(ids=ids, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            result['steps'].append(row)
            print(i, round(row['seconds'],4), row['input_tokens'], row['supervised'], sum(row['losses']),
                  row['norm'], row['lr'], [round(x/2**30,2) for x in row['allocated']], flush=True)
        result['state'] = snapshot(net, opt, sched)
        assert result['frozen_before'] == result['state']['frozen']
        if solo:
            # Full updates use no stochastic operations. Preserve the physical digest too.
            gpu = torch.cuda.get_rng_state()
            result['replicated_rng'] = digest(enumerate([torch.get_rng_state(),gpu,gpu]))
    except torch.cuda.OutOfMemoryError as e:
        result['oom'] = dict(error=str(e), step=len(result['steps'])+1, allocated=torch.cuda.max_memory_allocated(),
                             states=len(opt.state), grads=sum(p.grad is not None for p in net.parameters()))
    result['end'] = time.time()
    result['rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(a.out, result)
    if 'oom' in result:
        print(result['oom'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['full','lora'])
    p.add_argument('variant')
    p.add_argument('case', choices=['A','B','M','T','R','D'])
    p.add_argument('out', type=Path)
    p.add_argument('--backend', choices=['native','regional','script'], default='regional')
    p.add_argument('--source', choices=['init','pretrained'], default='pretrained')
    p.add_argument('--inputs', type=Path, default=REF/'inputs.json')
    trial(p.parse_args())
