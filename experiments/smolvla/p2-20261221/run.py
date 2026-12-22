"""Short, paired, single-GPU SmolVLA update trials on preprocessed inputs."""

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import resource
import statistics
import time
from pathlib import Path

import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, SmolVLAConfig
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from restore import CACHE, DEFAULT, sha

TASKS = (
    "Move the red block to the tray.",
    "Pick up the cube.",
    "Place the green object in the empty bowl on the right.",
    "Lift the cup.",
)


def build(source, manifest):
    torch.manual_seed(42)
    cfg = SmolVLAConfig.from_pretrained(str(CACHE / "smol"))
    cfg.push_to_hub = False
    cfg.vlm_model_name = str(CACHE / "vlm")
    # The complete policy already contains the backbone. Build without a second download.
    cfg.load_vlm_weights = False
    cfg.dtype = torch.bfloat16
    net = SmolVLAPolicy(cfg)
    net.model.vlm_with_expert.vlm.bfloat16()
    if source == "pretrained":
        path = CACHE / "smol/model.safetensors"
        expected = json.loads(manifest.read_text())["smol"]["files"][path.name]["sha256"]
        if sha(path) != expected:
            raise ValueError("Invalid policy weights")
        import safetensors

        with safetensors.safe_open(path, framework="pt", device="cpu") as data:
            assert set(data.keys()) == set(net.state_dict())
            for name, tensor in net.state_dict().items():
                src = data.get_tensor(name)
                assert (src.shape, src.dtype) == (tensor.shape, tensor.dtype), name
        SmolVLAPolicy._load_as_safetensor(net, str(path), "cpu", strict=True)
    net.cuda().train()
    assert not cfg.use_amp and cfg.train_expert_only and cfg.train_state_proj
    assert not any(p.requires_grad for p in net.model.vlm_with_expert.vlm.parameters())
    return net


def inputs(net, b, i):
    gen = torch.Generator().manual_seed(700 + i)
    tok = net.model.vlm_with_expert.processor.tokenizer
    tok.padding_side = "right"
    text = [TASKS[(j + i) % len(TASKS)] + "\n" for j in range(b)]
    x = tok(text, padding="max_length", truncation=True, max_length=48, return_tensors="pt")
    data = {
        OBS_LANGUAGE_TOKENS: x.input_ids,
        OBS_LANGUAGE_ATTENTION_MASK: x.attention_mask.bool(),
        "action": torch.randn(b, 50, 6, generator=gen),
        "observation.state": torch.randn(b, 6, generator=gen),
    }
    for key in net.config.image_features:
        data[key] = torch.randint(256, (b, 3, 256, 256), generator=gen, dtype=torch.uint8).float() / 255
    assert len(net.config.image_features) == 3
    if i == 1:
        data["pad.time.action"] = torch.arange(50)[None, :] >= (47 - torch.arange(b)[:, None] % 11)
    return {k: v.cuda() for k, v in data.items()}


def digest(items):
    h = hashlib.sha256()
    for name, t in items:
        h.update(str((name, str(t.dtype), tuple(t.shape))).encode())
        h.update(t.detach().reshape(-1).view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def audit(net, opt, sched):
    state = opt.state_dict()
    by_id = state["state"]
    finite = [torch.isfinite(v).all() for v in net.state_dict().values()]
    finite += [torch.isfinite(v).all() for vals in by_id.values() for v in vals.values() if v.is_cuda]
    assert torch.stack(finite).all().item()
    assert all(p.grad is None for p in net.parameters())
    assert len(by_id) == sum(p.requires_grad for p in net.parameters())
    return {
        "trainable": digest((k, v) for k, v in net.named_parameters() if v.requires_grad),
        "frozen": digest((k, v) for k, v in net.named_parameters() if not v.requires_grad),
        "buffers": digest(net.named_buffers()),
        "optimizer": {
            key: digest((idx, vals[key]) for idx, vals in sorted(by_id.items()))
            for key in ("step", "exp_avg", "exp_avg_sq")
        },
        "groups": hashlib.sha256(
            json.dumps(state["param_groups"], sort_keys=True).encode()
        ).hexdigest(),
        "scheduler": sched.state_dict(),
        "num_states": len(by_id),
        "rng": digest([("cpu", torch.get_rng_state()), ("cuda", torch.cuda.get_rng_state())]),
    }


def step(net, batch, opt, sched):
    net.train()
    loss, stats = net(batch)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), net.config.optimizer_grad_clip_norm)
    opt.step()
    opt.zero_grad()
    sched.step()
    return stats, norm


def trial(args, mode, record):
    net = build(args.source, args.manifest)
    backs = net.model.vlm_with_expert
    if mode != "ref":
        from rewrites import install

        install(net, mode)
    if args.compile:
        enc = backs.get_vlm_model().vision_model.encoder
        enc.forward = torch.compile(enc.forward, fullgraph=True, dynamic=False, backend="inductor")
    batches = [inputs(net, args.batch, i) for i in range(2)]
    preset = net.config.get_optimizer_preset()
    schedule = net.config.get_scheduler_preset()
    out = dict(
        mode=mode,
        model_size=sum(p.numel() for p in net.parameters()),
        trainable_size=sum(p.numel() for p in net.parameters() if p.requires_grad),
        parameter_count=sum(1 for _ in net.parameters()),
        attention=backs.get_vlm_model().vision_model.config._attn_implementation,
        preset=dataclasses.asdict(preset),
        schedule=dataclasses.asdict(schedule),
        input_hashes=[digest(b.items()) for b in batches],
        initial=digest(net.state_dict().items()),
        checks=[],
        timings_ms=[],
        peak_allocated=[],
        peak_reserved=[],
    )
    print("built", mode, out["model_size"], out["trainable_size"], flush=True)
    # Separate immutable CPU copy of the trainable start. No initial tensors in the timed peak.
    original = [(p, p.detach().cpu()) for p in net.parameters() if p.requires_grad]
    frozen = digest((k, v) for k, v in net.named_parameters() if not v.requires_grad)
    for stage in ("warmup", "audit", "time0", "time1"):
        if stage == "audit" and not record:
            continue
        with torch.no_grad():
            for p, value in original:
                p.copy_(value)
        opt = preset.build(net.get_optim_params())
        sched = schedule.build(opt, 100000)
        torch.manual_seed(20261221)
        for i, b in enumerate(batches):
            lr = opt.param_groups[0]["lr"]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter_ns()
            stats, norm = step(net, b, opt, sched)
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - t0) / 1e6
            if stage == "audit":
                snap = audit(net, opt, sched)
                assert snap["frozen"] == frozen
                out["checks"].append(dict(stats=stats, norm=norm.item(), lr=lr, **snap))
            if stage.startswith("time"):
                out["timings_ms"].append(ms)
                out["peak_allocated"].append(torch.cuda.max_memory_allocated())
                out["peak_reserved"].append(torch.cuda.max_memory_reserved())
            print(stage, i, round(ms, 3), stats["loss"], norm.item(), lr, flush=True)
        del sched, opt
    out["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", choices=["init", "pretrained"], default="init")
    cli.add_argument("--manifest", type=Path, default=DEFAULT)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--variant", default="ref")
    cli.add_argument("--reference", default="ref")
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--repeat", type=int, default=1)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")
    result = dict(
        source=args.source,
        batch=args.batch,
        variant=args.variant,
        compile_region="vision encoder" if args.compile else None,
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        rounds=[],
    )
    modes = list(dict.fromkeys((args.reference, args.variant)))
    for i in range(args.repeat):
        for key in modes if i % 2 == 0 else modes[::-1]:
            rec = trial(args, key, i == 0)
            result["rounds"].append(rec)
            gc.collect()
            torch.cuda.empty_cache()
            if len(result["rounds"]) >= 2 and len(modes) == 2:
                a, b = result["rounds"][:2]
                assert a["initial"] == b["initial"] and a["input_hashes"] == b["input_hashes"]
                result["exact"] = a["checks"] == b["checks"]
                result["differences"] = [
                    [k for k, v in x.items() if v != y[k]]
                    for x, y in zip(a["checks"], b["checks"], strict=True)
                ]
                result["medians_ms"] = {
                    m: statistics.median(
                        t for r in result["rounds"] if r["mode"] == m for t in r["timings_ms"]
                    )
                    for m in modes
                }
                print(result["exact"], result["differences"], result["medians_ms"], flush=True)
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
