import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'full-p0-20261221'
sys.path.insert(0,str(PREV))
from upstream import save,digest
from update import model,Feed,optimizer,step,snapshot
from paired import Job,compare
import torch

OUT=Path(os.environ.get('WAN_OUTPUT',ROOT/'results'))
OUT.mkdir(exist_ok=True,parents=True)

def meta():
    return dict(device=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),deterministic=torch.are_deterministic_algorithms_enabled(),
                sources={f.name:digest(f) for f in ROOT.glob('*.py')},
                parent=digest(PREV/'SHA256SUMS'))
