"""Backward liveness through a causal triangle. Restore the fixed external length."""

import torch


def install(tr, length):
    m = tr.model.module.backbone.language_backbone
    enc = m.encoder
    original = m.forward
    assert enc.attn_mask is not None and enc.pool_type == "none"
    assert torch.equal(enc.attn_mask, enc.build_causal_mask().to(enc.attn_mask))
    assert not any(isinstance(b, torch.nn.MultiheadAttention) and b.dropout for b in enc.modules())
    tr.saved = []

    def run(text, input_boxes=None, device=None):
        if not m.training or not isinstance(text[0], str) or input_boxes:
            return original(text, input_boxes, device)
        ids = m.tokenizer(text, context_length=m.context_length)
        k = ids.shape[1]
        assert not ids.is_cuda and length <= k
        n = length if not ids[:, length:].any() else k
        tr.saved.append([len(text), k, n])
        ids = ids.to(device, non_blocking=True)
        embed = enc.token_embedding(ids)
        attn = enc.attn_mask[:n, :n].contiguous()
        x = embed[:, :n].contiguous() + enc.positional_embedding[:n]
        z = enc.transformer(x, attn_mask=attn)
        y = m.resizer(enc.ln_final(z).transpose(0, 1))
        return ids.eq(0), torch.nn.functional.pad(y, (0, 0, 0, 0, 0, k - n)), embed.transpose(0, 1)

    m.forward = run


def inside(tr, length):
    m = tr.model.module.backbone.language_backbone
    enc = m.encoder
    assert torch.equal(enc.attn_mask, enc.build_causal_mask().to(enc.attn_mask))
    active = []

    def set_length(_, args):
        ids = args[0]
        active[:] = [length if not ids[:, length:].any() else ids.shape[1]]

    enc.token_embedding.register_forward_pre_hook(set_length)

    def enable(obj):
        inner = obj.forward

        def strip(x):
            n = active[0]
            y = inner(x[:, :n].contiguous())
            return torch.nn.functional.pad(y, (0, 0, 0, x.size(1) - n))

        obj.forward = strip

    for b in enc.transformer.resblocks:
        enable(b.mlp)
