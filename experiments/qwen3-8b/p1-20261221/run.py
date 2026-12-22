"""Fresh process per candidate. Archive only content digests, never model weights."""
import os,sys,json,resource,hashlib,argparse,time
from network import build,scheduler,torch
from recipe import write,ROOT,sha,Path
from update import install,update,sync

def digest(items):
    h=hashlib.sha256()
    count=0
    size=0
    for name,t in items:
        h.update(str((name,str(t.dtype),tuple(t.shape))).encode())
        count+=1;size+=t.numel()
        for b in t.detach().reshape(-1).split(2**23):
            h.update(b.contiguous().cpu().view(torch.uint8).numpy())
    return [count,size,h.hexdigest()]
def snapshot(net,opt,sched):
    names=list(net.named_parameters())
    d={'weights':digest((n,p) for n,p in names if p.requires_grad),
        'frozen':digest((n,p) for n,p in names if not p.requires_grad),
        'buffers':digest(net.named_buffers()),
        'rng':digest(enumerate([torch.get_rng_state(),*torch.cuda.get_rng_state_all()])),
        'scheduler':sched.state_dict(),'lr':[g['lr'] for g in opt.param_groups]}
    for key in ['step','exp_avg','exp_avg_sq']:
        d[key]=digest((n,opt.state[p][key]) for n,p in names if p.requires_grad)
    return d
def batch(data,case,step):
    if case=='T':return ['S'+str(48+(i+5*step)%16) for i in range(16)]
    if case=='A':return ['S'+str(k) for k in range(16*step,16*step+16)]
    if case=='B':return ['S'+str(k) for k in range(48+16*step,64+16*step)]
    keys=sorted((k for k in data if k.startswith('M')),key=lambda k:len(data[k]['ids']))
    return keys[step*12:step*12+12]+['S'+str(k) for k in range(step*4,step*4+4)]

def main(a):
    out=a.out
    out.parent.mkdir(parents=True,exist_ok=True)
    assert not out.exists()
    data=json.loads(a.inputs.read_text())
    torch.use_deterministic_algorithms(True)
    net,base,opt,info=build(a.mode,a.source)
    result=dict(mode=a.mode,source=a.source,backend=a.backend,variant=a.variant,case=a.case,
        sources={p.name:sha(p) for p in (ROOT/k for k in ('network.py','update.py','recipe.py','run.py'))},
        inputs=sha(a.inputs),devices=os.environ['CUDA_VISIBLE_DEVICES'],meta=info,
        steps=[],route=os.environ.get('P1_ROUTE','host') if a.mode=='full' else 'local',deterministic=torch.are_deterministic_algorithms_enabled(),start=time.time())
    sched=scheduler(opt,0 if a.case=='A' else 9)
    compact=install(net,base,a.mode,a.variant,a.backend)
    torch.manual_seed(42 if a.case=='A' else 142)
    result['initial']=digest(net.named_parameters())
    result['frozen_before']=digest((n,p) for n,p in net.named_parameters() if not p.requires_grad)
    for i in range(2):
        ids=batch(data,a.case,i)
        row=update(net,base,opt,sched,[data[k] for k in ids],compact)
        row.update(ids=ids,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        result['steps'].append(row)
        print(i,round(row['seconds'],4),row['input_tokens'],row['supervised'],sum(row['losses']),row['norm'],row['lr'],[round(x/2**30,2) for x in row['allocated']],flush=True)
    result['state']=snapshot(net,opt,sched)
    assert result['frozen_before']==result['state']['frozen']
    result['end']=time.time()
    write(out,result)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['lora','full'])
    parser.add_argument('variant')
    parser.add_argument('case',choices=['A','B','M','T'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--inputs',type=Path,default=ROOT/'inputs.json')
    parser.add_argument('--backend',choices=['native','eager','inductor','regional'],default='inductor')
    parser.add_argument('--source',choices=['init','pretrained'],default='pretrained')
    main(parser.parse_args())
