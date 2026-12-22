"""Restore only the pinned public files used by P0; default assumes archived features."""
import argparse
import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from upstream import CACHE, ROOT, PREV, FT, REV, HASHES, check_inputs, digest, save, json, torch

ARCHIVE='108c8c6978ff7f333b5e3a30d31fa15ef0fa5a245bc24e2242a4b15791b4052a'
REPOS={'model':('Wan-AI/Wan2.1-T2V-1.3B-Diffusers','0fad780a534b6463e45facd96134c9f345acfa5b'),
       'dataset':('finetrainers/crush-smol','55edef72ba33e10097a6800c091a8825f6114309')}


def sources():
    folder=CACHE/'upstream'
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f'ft-{REV}.tar.gz'
    if not path.is_file():
        with urllib.request.urlopen('https://codeload.github.com/huggingface/finetrainers/tar.gz/'+REV,timeout=120) as r:
            with path.with_suffix('.part').open('wb') as dst:
                shutil.copyfileobj(r,dst)
        path.with_suffix('.part').replace(path)
    if digest(path)!=ARCHIVE:
        raise RuntimeError('Finetrainers archive checksum')
    with tarfile.open(path) as tar:
        for name in ['finetrainers/'+n+'.py' for n in HASHES]+['finetrainers/args.py',
                'examples/training/sft/wan/crush_smol_lora/train.sh',
                'examples/training/sft/wan/crush_smol_lora/training.json']:
            out=FT.parent/name
            data=tar.extractfile('finetrainers-'+REV+'/'+name).read()
            if out.exists() and out.read_bytes()!=data:
                raise ValueError('Upstream modified: '+name)
            if not out.exists():
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_bytes(data)
    return ARCHIVE


def inputs(full):
    rows=json.loads((PREV/'download-checks.json').read_text())
    prefixes=['model/transformer/']
    if full:
        prefixes+=['model/tokenizer/','model/text_encoder/','model/vae/','dataset/']
    for item in rows:
        rel=item['kind']+'/'+item['file']
        if not any(rel.startswith(k) for k in prefixes):
            continue
        target=CACHE/rel
        if not target.is_file():
            from huggingface_hub import hf_hub_download
            repo,rev=REPOS[item['kind']]
            src=Path(hf_hub_download(repo_id=repo,revision=rev,filename=item['file'],
                     repo_type=item['kind']))
            if digest(src)!=item['sha256']:
                raise ValueError(rel)
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,target)
    return check_inputs(prefixes)


def environment():
    packages=['torch','torchvision','triton','diffusers','transformers','huggingface-hub','accelerate',
              'safetensors','numpy','pillow','av','sentencepiece']
    return dict(python=platform.python_version(),system=platform.platform(),
             packages={k:md.version(k) for k in packages},cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
             devices=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,driver_version',
                      '--format=csv'],text=True).splitlines(),repos=REPOS,finetrainers=REV,
             flags=dict(HF_HUB_OFFLINE=1,WANDB_MODE='disabled',OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,
                        TORCHINDUCTOR_COMPILE_THREADS=1,MAX_JOBS=1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    p.add_argument('--record',type=Path)
    opt=p.parse_args()
    data=dict(archive=sources(),files=inputs(opt.full),environment=environment())
    if opt.record:
        if opt.record.exists():
            raise FileExistsError(opt.record)
        save(opt.record,data)
    print('Verified',len(data['files']),'public inputs and Finetrainers',REV)
