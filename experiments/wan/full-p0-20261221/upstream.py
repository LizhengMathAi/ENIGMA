"""Pinned, read-only Finetrainers components without importing its logging/tracker stack."""
import ast
import __future__
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 't2v13b-20261219'
CACHE = Path(os.environ.get('WAN_CACHE', Path.home()/'.cache/gradient-agent/wan21'))
REV = '684c0db37a97f3900b4dafdb5d21be9e84157c09'
FT = CACHE/'upstream'/('finetrainers-'+REV)/'finetrainers'
HASHES = {
    'functional/video': '3dcc112a671c9201070d7162f7642af3701e7ed4a6c60f0fa69a7264f84660e4',
    'functional/diffusion': '676e84c252cfe8c8af51e6d74861763330e3e43b1f74f064343fde8f1d0ea7a0',
    'processors/t5': 'aa023dede6b9b855c187c329b57ec299407c8824f6a0df7e8d1624c184de6b6c',
    'models/wan/base_specification': '92357b3cba896ec999a4ab1430546302df55d123d2c7d291695ab35621f8743a',
    'optimizer': 'c3c67ba3c377732df85a6029ba581ceb1e83990928d542df69c97be16fca2964',
    'utils/diffusion': 'd74094d3fb91060126a3a211f900bfabe84af641c4d5e3e1ff7871bb0aa6333c',
    'utils/torch': '8af82583871db06e955632aa11d766370b95c4cdd998fa26983acbabfae653e6',
    'utils/activation_checkpoint': '2102139373fad833e1005d6730d1bea98ea31bbef83f3e1c3e535e808ebabca4',
    'trainer/sft_trainer/trainer': 'b9d27728c6dc5ab8c00eb9054abb3c8f89579211f72d73466b600bc21aa4409b',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for buf in iter(lambda: fp.read(8 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def functions(src, names, cls=None, **bindings):
    """Execute only the requested function bodies from an exact verified upstream revision."""
    path = FT/(src+'.py')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[src]:
        raise RuntimeError(f'Wrong Finetrainers source: {path}')
    body = ast.parse(data).body
    if cls:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls)
    nodes = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    env = dict(torch=torch, **bindings)
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), 'exec',
                 flags=__future__.annotations.compiler_flag), env)
    return SimpleNamespace(**{name:env[name] for name in names})


def check_inputs(kinds):
    rows = json.loads((PREV/'download-checks.json').read_text())
    checked = {}
    for row in rows:
        rel = row['kind']+'/'+row['file']
        if any(rel.startswith(prefix) for prefix in kinds):
            if digest(CACHE/rel) != row['sha256']:
                raise RuntimeError('Input hash mismatch: '+rel)
            checked[rel] = row['sha256']
    assert all(any(x.startswith(k) for x in checked) for k in kinds)
    return checked
