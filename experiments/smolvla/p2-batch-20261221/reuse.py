"""Optional exact per-sample materialization across visits. Raises on stale inputs."""

import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from partition import invariant


class StoredRows:
    def __init__(self, net):
        self.net = net
        self.model = net.model
        self.joint = net.model.vlm_with_expert
        self.images = net.prepare_images
        self.prefix = self.model.embed_prefix
        self.keys = tuple(net.config.image_features) + (
            OBS_LANGUAGE_TOKENS,
            OBS_LANGUAGE_ATTENTION_MASK,
        )
        self.weights = list(self.joint.vlm.parameters()) + list(self.joint.vlm.buffers())
        assert not any(x.requires_grad for x in self.weights)
        self.entries = {}
        self.joint._precomputed = None

    def version(self):
        vals = tuple(self.joint.vlm.parameters()) + tuple(self.joint.vlm.buffers())
        if self.joint.vlm.training or any(v.requires_grad for v in vals):
            raise ValueError("The input tower must remain frozen and in eval mode")
        return tuple((v.data_ptr(), v._version) for v in vals)

    def fields(self, batch):
        names = self.keys + tuple(
            k + "_padding_mask" for k in self.keys[:-2] if k + "_padding_mask" in batch
        )
        return {k: batch[k] for k in names}

    @torch.no_grad()
    def store(self, key, batch):
        """Run once per immutable input version. This cost belongs to the first visit."""
        x = self.fields(batch)
        assert all(not a.requires_grad for a in x.values())
        images, masks = self.images(batch)
        tokens = x[OBS_LANGUAGE_TOKENS]
        p, pad, groups = self.prefix(
            images,
            masks,
            tokens,
            x[OBS_LANGUAGE_ATTENTION_MASK],
            state=torch.zeros(len(tokens), 32, device=tokens.device),
        )
        tail = torch.ones((len(p), 50), device=p.device, dtype=torch.bool)
        valid = torch.cat((pad, tail), 1)
        mask = make_att_2d_masks(valid, torch.cat((groups, tail.float()), 1))
        ids = valid.cumsum(1) - 1
        kv = invariant(self.joint, p, mask, ids)
        self.entries[key] = (self.version(), {k: v.clone() for k, v in x.items()}, kv, pad, groups)
        return sum(a.nbytes for a in (kv, pad, groups, *x.values()))

    @torch.no_grad()
    def join(self, keys, new_key):
        records = [self.entries[k] for k in keys]
        version = self.version()
        fields = records[0][1].keys()
        if not all(v == version and a.keys() == fields for v, a, *_ in records):
            raise ValueError("Cannot join incompatible entries")
        source = {k: torch.cat([item[1][k] for item in records]) for k in fields}
        self.entries[new_key] = (
            version,
            source,
            *(torch.cat([r[i] for r in records]) for i in (2, 3, 4)),
        )
        for key in keys:
            if key != new_key:
                del self.entries[key]

    @torch.no_grad()
    def lookup(self, batch):
        # The caller supplies a candidate key and row permutation. Compare bytes before use.
        key, idx = batch["_p2"]
        expected, source, kv, pad, groups = self.entries[key]
        x = self.fields(batch)
        if x.keys() != source.keys() or expected != self.version():
            raise ValueError("Frozen parameters or input fields changed")
        valid = []
        for name, v in x.items():
            old = source[name]
            if (
                v.dtype != old.dtype
                or v.shape[1:] != old.shape[1:]
                or len(v) != len(idx)
                or v.requires_grad
            ):
                raise ValueError("Input signature changed")
            valid.append(
                (v.contiguous().view(torch.uint8) == old.index_select(0, idx).view(torch.uint8)).all()
            )
        if not torch.stack(valid).all().item():
            raise ValueError("New image, language, mask or ordering. Refresh this entry.")
        self.joint._precomputed = kv.index_select(0, idx)
        return pad.index_select(0, idx), groups.index_select(0, idx)

    def enable(self):
        def prefix(pad, groups, lang_tokens, lang_masks, state):
            current = self.model.state_proj(state)
            assert current.ndim == 2
            # This path consumes exactly one live row. The two masks retain the full domain.
            return current[:, None, :], pad, groups

        self.net.prepare_images = self.lookup
        self.model.embed_prefix = prefix
