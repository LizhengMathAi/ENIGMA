"""Restore a public model by immutable revision. All downloads stay outside the project."""
from pathlib import Path
import os, json, hashlib, urllib.request, concurrent.futures, time, shutil, argparse
CACHE=Path(os.environ.get('QWEN8_CACHE',Path.home()/'.cache/gradient-agent/qwen3-8b'))
REV='b968826d9c46dd6066d109eabc6255188de91218'
REPO='Qwen/Qwen3-8B'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**21),b''): h.update(buf)
    return h.hexdigest()
def restore(workers):
    model=CACHE/'model'
    model.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60) as r:
        meta=json.load(r)
    assert meta['sha']==REV
    files={f['rfilename']:f for f in meta['siblings'] if f['rfilename'].endswith(('.txt','.json','.safetensors'))}
    def download(task):
        name,start,stop,path=task
        for i in range(12):
            offset=path.stat().st_size if path.exists() else 0
            if offset==stop-start: return
            assert offset<stop-start
            try:
                a=start+offset
                url=f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true'
                req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{stop-1}'})
                with urllib.request.urlopen(req,timeout=90) as r:
                    if r.status==206:
                        assert r.headers['Content-Range']==f"bytes {a}-{stop-1}/{files[name]['size']}"
                    else:
                        assert a==0 and stop==files[name]['size']
                    with path.open('ab') as fp:
                        while block:=r.read(2**17): fp.write(block)
                if path.stat().st_size==stop-start:
                    print(time.strftime('%T'),name,start,stop,flush=True)
                    return
            except Exception as exc:
                print('retry',name,start,i,type(exc).__name__,getattr(exc,'code',None),flush=True)
                time.sleep(min(60,2**i))
        raise RuntimeError((name,start))
    checks={}
    def verify(name):
        p=model/name
        meta=files[name]
        assert p.stat().st_size==meta['size']
        digest=sha(p)
        if 'lfs' in meta: assert digest==meta['lfs']['sha256']
        else: assert hashlib.sha1(b'blob '+str(meta['size']).encode()+b'\0'+p.read_bytes()).hexdigest()==meta['blobId']
        checks[name]=digest
        print('verified',name,digest,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        todo={}
        for name in sorted(files,key=lambda x:('safetensors'==x.split('.')[-1],x)):
            p=model/name
            if p.exists():
                verify(name)
                continue
            n=files[name]['size']
            tmp=model/(name+'.part')
            chunk=32*2**20
            tasks=[]
            for j in range(0,n,chunk):
                path=tmp if j==0 else model/(name+'.part.'+str(j))
                tasks.append((path,pool.submit(download,(name,j,min(n,j+chunk),path))))
            todo[name]=tasks
        for name,tasks in todo.items():
            for path,f in tasks:f.result()
            tmp=tasks[0][0]
            if len(tasks)>1:
                merged=model/(name+'.merged')
                with merged.open('wb') as dst:
                    for path,_ in tasks:
                        with path.open('rb') as src: shutil.copyfileobj(src,dst,2**20)
                merged.replace(model/name)
            else: tmp.replace(model/name)
            verify(name)
            for path,_ in tasks:
                if path.exists(): path.unlink()
    (CACHE/'model.json').write_text(json.dumps(dict(repo=REPO,revision=REV,sha256=checks),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    restore(p.parse_args().workers)
