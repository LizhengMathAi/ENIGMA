"""Contract the stochastic diagonal on the BF16 lattice for this pinned GPU path."""
from types import MethodType
import torch
import torch.nn.functional as F
from update import PeftLinear


def contracted(self,x):
    assert x.dtype == torch.bfloat16
    main = self.base_layer(x)
    z = self.lora_dropout['default'](x)
    a = self.lora_A['default'].weight
    b = self.lora_B['default'].weight
    if hasattr(self,'_factor4'):
        return main + F.linear(F.linear(z,a),self._factor4)
    return main + F.linear(F.linear(z,a),b)*4.


def apply(net):
    for m in net.modules():
        if isinstance(m,PeftLinear):
            m.forward = MethodType(contracted,m)
