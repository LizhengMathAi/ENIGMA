"""Check the summation order of the untied 151936 by 4096 readout."""
import sys,json,hashlib
from pathlib import Path
from outer import torch,sweep
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)
out=Path(sys.argv[1])
sizes=[15,17,21,25,37,49,54,55,58,60,66]
rows=[]
for k in sizes[int(sys.argv[2])::3]:
    m,n=151936,4096
    a,b=[torch.zeros((16,96,d),device='cuda',dtype=torch.bfloat16) for d in (m,n)]
    for v in (a,b):v[0,:k].normal_()
    ref=a[0,:k].t()@b[0,:k]
    counts=[]
    for j in range((k+31)//32):
        y=sweep(a.roll(-j*32,1),b.roll(-j*32,1),128,64)
        counts.append(int((ref.view(torch.int16)!=y.view(torch.int16)).sum()))
        del y
    print(k,counts,flush=True)
    rows.append([k,counts])
with out.open('x') as f:
    json.dump(dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows),f)
