"""Training-only transformations for the pinned SmolVLA policy. No change to stored parameters."""

import math
from functools import partial
from types import MethodType

import torch
import torch.nn.functional as F
from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding


def views(self, images, img_masks, lang_tokens, lang_masks, state=None):
    # All pixels are live. Only the independent view and sample indices are combined.
    v = self.vlm_with_expert
    count, b = len(images), state.shape[0]
    assert count == 3 and state.ndim == 2 and not self.add_image_special_tokens
    joint = v.embed_image(torch.cat(images, 0))
    n, d = joint.shape[1:]
    scale = joint.new_tensor(math.sqrt(d)) if self.round_scale else math.sqrt(d)
    joint = joint * scale
    packed = joint.reshape(count, b, n, d).transpose(0, 1).reshape(b, count * n, d)
    visible = torch.stack(img_masks, 1).repeat_interleave(n, dim=1)
    txt = v.embed_language_tokens(lang_tokens) * math.sqrt(d)
    condition = self.state_proj(state)[:, None, :]
    x = torch.cat((packed, txt, condition), dim=1)
    valid = torch.cat((visible, lang_masks, torch.ones_like(lang_masks[:, :1])), dim=1)
    groups = torch.zeros_like(valid)
    groups[:, -1] = True
    return x, valid, groups


def factor(a, c, weight, bias):
    left, right = weight.chunk(2, dim=1)
    return F.linear(a, left) + F.linear(c, right, bias)[:, None, :]


def fold(self, noisy_actions, timestep):
    a = self.action_in_proj(noisy_actions)
    c = create_sinusoidal_pos_embedding(
        timestep, a.shape[-1], self.config.min_period, self.config.max_period, device=a.device
    ).to(a.dtype)
    proj = self.action_time_mlp_in
    z = self.action_time_mlp_out(F.silu(factor(a, c, proj.weight, proj.bias)))
    return (
        z,
        torch.ones(z.shape[:2], device=a.device, dtype=torch.bool),
        torch.ones(z.shape[:2], device=a.device, dtype=z.dtype),
    )


def angles(pos, d):
    expo = (2.0 / d) * torch.arange(d // 2, dtype=torch.float32, device=pos.device)
    r = (pos[..., None].float() / (10000**expo)[None, None, :])[..., None, :]
    return r.sin(), r.cos()


def rotate(x, tables, ordered=False):
    s, c = tables
    a, b = x.float().chunk(2, -1)
    if ordered:
        out = torch.empty_like(x, dtype=torch.float32)
        h = x.shape[-1] // 2
        out[..., :h] = a * c - b * s
        out[..., h:] = b * c + a * s
        return out.to(x.dtype)
    return torch.cat((a * c - b * s, b * c + a * s), -1).to(x.dtype)


def finish(layer, h, attended, ordered=False):
    # Keep upstream in-place addition dtype, including BF16 + FP32.
    o = layer.self_attn.o_proj(attended.to(layer.self_attn.o_proj.weight.dtype))
    o += h
    skip = o.clone() if ordered else o
    z = layer.mlp(layer.post_attention_layernorm(o))
    z += skip
    return z


def sliced(self, attention_mask, position_ids, inputs_embeds, past_key_values=None, use_cache=False):
    if use_cache or past_key_values is not None or not self.training:
        raise ValueError("Only full training updates are supported")
    p, x = inputs_embeds
    text = self.get_vlm_model().text_model
    expert = self.lm_expert
    b, n = p.shape[:2]
    d = self.vlm.config.text_config.head_dim
    full = angles(position_ids, d)
    prefix = (full[0][:, :n], full[1][:, :n])
    suffix_ids = position_ids[:, n:]
    suffix = angles(suffix_ids - suffix_ids.min(1, keepdim=True).values, d)
    attn = self.get_attention_interface()
    ordered = self.ordered
    rot = partial(rotate, ordered=ordered)
    end = partial(finish, ordered=ordered)
    for i, (prefix_layer, e) in enumerate(zip(text.layers, expert.layers, strict=True)):
        last = i == self.num_vlm_layers - 1
        u, w = prefix_layer.self_attn, e.self_attn
        hp = prefix_layer.input_layernorm(p).to(u.q_proj.weight.dtype)
        if ordered and not last:
            qp = u.q_proj(hp).view(b, n, -1, d)
        if not ordered:
            hx = e.input_layernorm(x).to(w.q_proj.weight.dtype)
        kp = u.k_proj(hp).view(b, n, -1, d)
        vp = u.v_proj(hp).view(b, n, -1, d)
        if ordered:
            hx = e.input_layernorm(x).to(w.q_proj.weight.dtype)
        qx = w.q_proj(hx).view(b, x.size(1), -1, d)
        if i % 2 == 0:
            if not ordered:
                qp = u.q_proj(hp).view(b, n, -1, d)
            kx = w.k_proj(hx).view(b, x.size(1), -1, d)
            vx = w.v_proj(hx).view(b, x.size(1), -1, d)
            y = attn(
                attention_mask,
                b,
                d,
                rot(torch.cat((qp, qx), 1), full),
                rot(torch.cat((kp, kx), 1), full),
                torch.cat((vp, vx), 1),
            )
            # As upstream, cast before slicing. Preserve the head/channel order.
            py = y.to(u.o_proj.weight.dtype)[:, :n]
            xy = y.to(w.o_proj.weight.dtype)[:, n:]
        else:
            rk = rot(kp, prefix)
            if not last:
                if not ordered:
                    qp = u.q_proj(hp).view(b, n, -1, d)
                py = attn(attention_mask[:, :n, :n], b, d, rot(qp, prefix), rk, vp)
            k = w.k_proj(rk.to(w.k_proj.weight.dtype).reshape(b, n, -1)).view(b, n, -1, d)
            v = w.v_proj(vp.to(w.v_proj.weight.dtype).reshape(b, n, -1)).view(b, n, -1, d)
            xy = attn(attention_mask[:, n:, :n], b, d, rot(qx, suffix), k, v)
        if not last:
            p = end(prefix_layer, p, py)
        x = end(e, x, xy)
    # The training objective projects only onto this component.
    return [None, expert.norm(x)], None


def install(policy, variant):
    model = policy.model
    v = model.vlm_with_expert
    cfg = policy.config
    if not (
        cfg.train_expert_only
        and cfg.train_state_proj
        and cfg.freeze_vision_encoder
        and cfg.attention_mode == "cross_attn"
        and v.num_vlm_layers == v.num_expert_layers == 16
        and v.self_attn_every_n_layers == 2
        and cfg.prefix_length == 0
        and not cfg.add_image_special_tokens
        and cfg.chunk_size == 50
    ):
        raise ValueError("Unsupported configuration")
    opts = set(variant.split("+"))
    if not opts or opts - {"views", "slice", "fold", "replay", "pack", "ordered", "grid"}:
        raise ValueError(variant)
    if opts & {"views", "pack"}:
        model.round_scale = "pack" in opts
        model.embed_prefix = MethodType(views, model)
    if opts & {"slice", "ordered"}:
        v.ordered = "ordered" in opts
        v.forward = MethodType(sliced, v)
    if "fold" in opts:
        model.embed_suffix = MethodType(fold, model)
    if "grid" in opts:
        fixed_grid(v)
    if "replay" in opts:
        capture(v)
    return policy


class TrainingPair(torch.nn.Module):
    """A graph input must include the entire changing mask and every live activation."""

    def __init__(self, joint):
        super().__init__()
        self.joint = joint
        self.original = joint.forward

    def forward(self, p, x, mask, ids):
        return self.original(
            attention_mask=mask,
            position_ids=ids,
            inputs_embeds=[p, x],
            past_key_values=None,
            use_cache=False,
        )[0][1]


def capture(joint):
    pair = TrainingPair(joint)
    replay = None
    signature = None

    def forward(attention_mask, position_ids, inputs_embeds, past_key_values=None, use_cache=False):
        nonlocal replay, signature
        if (
            not joint.training
            or use_cache
            or past_key_values is not None
            or not torch.is_grad_enabled()
        ):
            raise ValueError("Replay requires a training step with gradients and no KV cache")
        values = (*inputs_embeds, attention_mask, position_ids)
        sig = [(x.shape, x.dtype, x.device, x.requires_grad) for x in values]
        if replay is None:
            fixed = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in values)
            replay = torch.cuda.make_graphed_callables(pair, fixed, num_warmup_iters=2)
            signature = sig
        if sig != signature:
            raise ValueError("Change of replay signature")
        return [None, replay(*values)], None

    joint.forward = forward


def fixed_grid(joint):
    """Specialize the geometry of a full rectangular view, without caching pixels."""
    original = joint.embed_image
    vision = joint.get_vlm_model().vision_model
    connector = joint.get_vlm_model().connector
    emb = vision.embeddings
    constants = {}
    graph = None
    fixed = None
    output = None

    def encode():
        patches = emb.patch_embedding(fixed.to(vision.dtype)).flatten(2).transpose(1, 2)
        h = patches + constants["pos"]
        h = vision.encoder(inputs_embeds=h, attention_mask=constants["mask"]).last_hidden_state
        return connector(vision.post_layernorm(h))

    def position(module, args, out):
        constants["pos"] = out

    def mask(module, args, kwargs):
        constants["mask"] = kwargs["attention_mask"]

    @torch.no_grad()
    def embed(image):
        nonlocal graph, fixed, output
        if image.requires_grad or vision.training or connector.training:
            raise ValueError("Only frozen camera computation is supported")
        if graph is None:
            # Upstream embed_image always passes patch_attention_mask=None, even for
            # padded views. Both constants depend only on the image shape and frozen weights.
            p = emb.position_embedding.register_forward_hook(position)
            m = vision.encoder.register_forward_pre_hook(mask, with_kwargs=True)
            try:
                check = original(image)
            finally:
                p.remove()
                m.remove()
            fixed = image.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    encode()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = encode()
            graph.replay()
            if not torch.equal(output, check):
                raise ValueError("Frozen-grid mismatch at capture")
        if (fixed.shape, fixed.dtype, fixed.device) != (image.shape, image.dtype, image.device):
            raise ValueError("Changed camera signature")
        fixed.copy_(image)
        graph.replay()
        return output.clone()

    joint.embed_image = embed
