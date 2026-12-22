"""Log metadata for unique primal buffers reachable from the adjoint."""

import torch


def trace(tr, block_indices):
    trunk = tr.model.module.backbone.vision_backbone.trunk
    tr.saved = {}
    for i in block_indices:
        fn = trunk.blocks[i].forward

        def wrap(x, idx=i, f=fn):
            m = tr.saved.setdefault(idx, [])
            info = []
            m.append(info)
            owners = {}

            def pack(t):
                if t.numel() >= 500000:
                    storage = t.untyped_storage()
                    key = owners.setdefault(storage.data_ptr(), len(owners))
                    info.append(
                        dict(
                            id=key,
                            size=storage.nbytes(),
                            shape=list(t.shape),
                            dtype=str(t.dtype),
                            stride=list(t.stride()),
                            producer=type(t.grad_fn).__name__,
                        )
                    )
                return t.detach()

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
                return f(x)

        trunk.blocks[i].forward = wrap
