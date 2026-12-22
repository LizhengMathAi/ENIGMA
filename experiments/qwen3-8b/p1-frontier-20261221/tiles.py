"""Probe leading/trailing 32-row block for each actual operand shape, no weight data."""
from outer import torch,sweep
from pathlib import Path
import json,sys,hashlib
torch.use_deterministic_algorithms(True)
torch.manual_seed(42)
out=Path(sys.argv[1])
m,n=map(int,sys.argv[2:4])
rows=[]
for k in [31,32,33,34,35,41,54,64,65,67,69,70,73,75,81,88,95,96]:
    a,b=[torch.randn((16,96,t),device='cuda',dtype=torch.bfloat16) for t in (m,n)]
    a[:,k:].zero_()
    b[:,k:].zero_()
    def product():
        x=None
        for i in range(16):
            y=a[i,:k].t()@b[i,:k]
            if x is None:x=y
            else:x.add_(y)
        return x
    ref=product()
    mismatches=[]
    for j in range((k+31)//32):
        y=sweep(a.roll(-32*j,1),b.roll(-32*j,1),128,64)
        mismatches.append(int((y.view(torch.int16)!=ref.view(torch.int16)).sum()))
    print(k,mismatches,flush=True)
    rows.append([k,mismatches])
out.write_text(json.dumps(dict(m=m,n=n,rows=rows,torch=torch.__version__,
                        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
