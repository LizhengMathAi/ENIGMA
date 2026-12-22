"""Two independent reference placements. L uses the 32 longest retained records."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'p1-history-20261221'))
from advance import A,B,C,torch,old,sha,batch,write
import engine,run

def choose(data,case,i):
    if case=='M':return batch(data,'M',i)
    assert case=='L' and i in (0,1)
    keys=sorted((k for k in data if k.startswith('M')),key=lambda k:len(data[k]['ids']))[-32:]
    assert len(keys)==32 and len(data[keys[-1]]['ids'])==2048
    return keys[16*i:16*(i+1)]

def measured(out,result):
    result['sources'][str(Path(__file__).resolve().relative_to(HERE.parent))]=sha(Path(__file__))
    write(out,result)

def main(a):
    assert sha(a.inputs)=='9c1fe340d52495f2cdc91d8d2366995a1bbb387a186ce5e0354db217c1f64c15'
    assert not a.out.exists() and not sys.flags.optimize
    a.prefix=False
    a.mode='full'
    run.batch=engine.batch=choose
    run.write=engine.write=measured
    if a.variant=='stock':
        assert torch.cuda.device_count()==2
        run.main(a)
    else:
        assert torch.cuda.device_count()==1
        if a.case=='L':
            def config(args,result,net,base,opt,sched):
                from windows import Windows
                # Same placement on the two L controls. Allow for the longer live ranges.
                stage=Windows(8.,interleave=False)
                meter=engine.Marker()
                def commit(o):
                    meter.mark('clipped')
                    stage.step(o)
                    meter.mark('states_ready')
                old.window_step=commit
                result['stream']=stage.stats
                result['capacity']=stage.capacity
                def step(rows):
                    meter.events.clear()
                    meter.mark('start')
                    row=old.update(net,base,opt,sched,rows,True)
                    row['events_ms']=meter.read()
                    return row
                return step
            engine.configure=config
        engine.experiment(a)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variant',choices=['stock','bounded','selective'])
    p.add_argument('case',choices=['M','L'])
    p.add_argument('out',type=Path)
    p.add_argument('--source',default='pretrained',choices=['init','pretrained'])
    p.add_argument('--inputs',type=Path,default=A/'inputs.json')
    p.add_argument('--backend',default='native',choices=['native','regional'])
    main(p.parse_args())
