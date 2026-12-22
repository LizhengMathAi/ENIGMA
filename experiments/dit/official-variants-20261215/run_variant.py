"""Isolated official DiT-architecture update: eager vs manual CUDA Graph.

The vendor directory contains a pinned copy of the upstream DiT repository.
The model layers and 12 named configurations come from its models.py. This
experiment uses the prior fixed-variance epsilon-MSE objective (learn_sigma=False)
and an explicit class-drop mask; it is not the paper's full diffusion loss.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "vendor" / "timm_package"), str(HERE / "vendor" / "DiT")]
import torch
import torch.nn.functional as F
from models import DiT_models

DEVICE = "cuda:0"
BATCH = 1
LATENT = 32
WARMUP = 2
SAMPLES = 5
STEPS_PER_SAMPLE = 3


class TrainingModel(torch.nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.dit = DiT_models[variant](input_size=LATENT, learn_sigma=False)
        # Unlike the paper's zero initialization, exercise gradients throughout
        # every block on the first step, as in the previous reduced-DiT test.
        with torch.no_grad():
            for block in self.dit.blocks:
                torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.02)
                torch.nn.init.normal_(block.adaLN_modulation[-1].bias, std=0.02)
            torch.nn.init.normal_(self.dit.final_layer.adaLN_modulation[-1].weight, std=0.02)
            torch.nn.init.normal_(self.dit.final_layer.adaLN_modulation[-1].bias, std=0.02)
            torch.nn.init.normal_(self.dit.final_layer.linear.weight, std=0.02)
        half = self.dit.t_embedder.frequency_embedding_size // 2
        self.register_buffer("time_freqs", torch.exp(-math.log(10000.0) *
            torch.arange(half, dtype=torch.float32) / half), persistent=False)

    def forward(self, x, t, y, drop):
        m = self.dit
        x = m.x_embedder(x) + m.pos_embed
        phase = t[:, None].float() * self.time_freqs[None]
        t = m.t_embedder.mlp(torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1))
        y = m.y_embedder(y, self.training, force_drop_ids=drop)
        c = t + y
        for block in m.blocks:
            x = block(x, c)
        return m.unpatchify(m.final_layer(x, c))


def make_model(variant):
    torch.manual_seed(2026)
    model = TrainingModel(variant).to(DEVICE).train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=0,
                                  foreach=False, capturable=True)
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        optimizer.state[parameter] = {"step": torch.zeros((), device=DEVICE),
            "exp_avg": torch.zeros_like(parameter), "exp_avg_sq": torch.zeros_like(parameter)}
    return model, optimizer


def make_data():
    generator = torch.Generator(device=DEVICE).manual_seed(1977)
    return (torch.randn((BATCH, 4, LATENT, LATENT), device=DEVICE, generator=generator),
            torch.randint(0, 1000, (BATCH,), device=DEVICE, generator=generator),
            torch.randint(0, 1000, (BATCH,), device=DEVICE, generator=generator),
            torch.zeros((BATCH,), device=DEVICE, dtype=torch.long),
            torch.randn((BATCH, 4, LATENT, LATENT), device=DEVICE, generator=generator))


def update(model, optimizer, data):
    optimizer.zero_grad(set_to_none=False)
    prediction = model(*data[:4])
    loss = F.mse_loss(prediction, data[4])
    loss.backward()
    optimizer.step()
    return prediction, loss


def snapshot(model, optimizer, prediction, loss):
    result = {"prediction": prediction.detach().cpu().clone(),
              "loss": loss.detach().cpu().clone()}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        state = optimizer.state[parameter]
        for suffix, tensor in (("weight", parameter), ("grad", parameter.grad),
                               ("exp_avg", state["exp_avg"]),
                               ("exp_avg_sq", state["exp_avg_sq"]),
                               ("optimizer_step", state["step"])):
            result[f"{name}.{suffix}"] = tensor.detach().cpu().clone()
    for name, tensor in model.named_buffers():
        result[f"buffer.{name}"] = tensor.detach().cpu().clone()
    return result


def compare(actual, expected):
    failures = []
    worst = 0.0
    for name, wanted in expected.items():
        got = actual[name]
        if got.shape != wanted.shape or got.dtype != wanted.dtype:
            failures.append({"name": name, "reason": "shape_or_dtype"})
            continue
        difference = (got.float() - wanted.float()).abs().max().item()
        worst = max(worst, difference)
        # Weight-only floor follows the earlier DiT experiment. All other
        # values use a tight relative check for floating point operations.
        atol = 1e-7 if name.endswith(".weight") else 1e-8
        if not torch.allclose(got, wanted, rtol=1e-5, atol=atol, equal_nan=False):
            failures.append({"name": name, "max_abs": difference})
    return {"checks": len(expected), "failures": failures[:8],
            "failure_count": len(failures), "max_abs": worst}


def measure(call):
    for _ in range(WARMUP):
        call()
    torch.cuda.synchronize()
    samples, peaks = [], []
    for _ in range(SAMPLES):
        torch.cuda.reset_peak_memory_stats(DEVICE)
        started = time.perf_counter()
        for _ in range(STEPS_PER_SAMPLE):
            call()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) * 1000 / STEPS_PER_SAMPLE)
        peaks.append(torch.cuda.max_memory_allocated(DEVICE) / 1048576)
    return {"median_ms": statistics.median(samples), "samples_ms": samples,
            "peak_allocated_mib": max(peaks)}


def eager_phase(variant):
    model, optimizer = make_model(variant)
    data = make_data()
    for _ in range(2):
        prediction, loss = update(model, optimizer, data)
    torch.cuda.synchronize()
    expected = snapshot(model, optimizer, prediction, loss)
    measured = measure(lambda: update(model, optimizer, data))
    count = sum(p.numel() for p in model.parameters())
    del model, optimizer, data, prediction, loss
    gc.collect()
    torch.cuda.empty_cache()
    return expected, measured, count


def graph_phase(variant, expected):
    model, optimizer = make_model(variant)
    data = make_data()
    static = tuple(torch.empty_like(x) for x in data)
    for target, value in zip(static, data):
        target.copy_(value)
    # Warm up outside capture; restore from the deterministic CPU initialization
    # by recreating the model, avoiding a second persistent GPU model copy.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(WARMUP):
            update(model, optimizer, static)
    torch.cuda.current_stream().wait_stream(stream)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    model, optimizer = make_model(variant)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prediction, loss = update(model, optimizer, static)
    # Capture executes once; reset to the same initial weights and empty slots.
    # Recreating the model while the graph exists would change captured addresses.
    initial, _ = make_model_cpu(variant)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            parameter.copy_(dict(initial.named_parameters())[name].to(DEVICE))
            state = optimizer.state[parameter]
            state["step"].zero_(); state["exp_avg"].zero_(); state["exp_avg_sq"].zero_()
            parameter.grad.zero_()
    del initial
    gc.collect()
    for _ in range(2):
        for target, value in zip(static, data):
            target.copy_(value)
        graph.replay()
    torch.cuda.synchronize()
    actual = snapshot(model, optimizer, prediction, loss)
    validation = compare(actual, expected)
    del expected, actual
    gc.collect()
    if validation["failure_count"]:
        return validation, None
    def call():
        for target, value in zip(static, data):
            target.copy_(value)
        graph.replay()
    measured = measure(call)
    del model, optimizer, data, static, graph, prediction, loss
    gc.collect()
    torch.cuda.empty_cache()
    return validation, measured


def make_model_cpu(variant):
    torch.manual_seed(2026)
    return TrainingModel(variant), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=list(DiT_models))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    record = {"variant": args.variant, "status": "running", "batch": BATCH,
        "latent_shape": [BATCH, 4, LATENT, LATENT],
        "gpu": torch.cuda.get_device_name(DEVICE), "torch": torch.__version__,
        "cuda": torch.version.cuda, "official_commit": "ed81ce2229091fd4ecc9a223645f95cf379d582b",
        "loss_scope": "epsilon MSE, learn_sigma=False; VAE, EMA, DDP excluded",
        "measurement": {"warmup": WARMUP, "samples": SAMPLES,
                        "steps_per_sample": STEPS_PER_SAMPLE,
                        "excluded": "initialization, capture, warmup and data generation"}}
    path = HERE / "results" / (args.variant.replace("/", "-") + ".json")
    path.parent.mkdir(exist_ok=True)
    try:
        expected, eager, count = eager_phase(args.variant)
        record["parameters"] = count
        record["eager"] = eager
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(args.variant, "eager", eager["median_ms"], flush=True)
        validation, graphed = graph_phase(args.variant, expected)
        record["validation"] = validation
        if graphed is None:
            record["status"] = "incorrect"
        else:
            record["status"] = "measured"
            record["graphed"] = graphed
            record["speedup"] = eager["median_ms"] / graphed["median_ms"]
            record["peak_ratio"] = graphed["peak_allocated_mib"] / eager["peak_allocated_mib"]
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-5000:]
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(args.variant, record["status"], record.get("speedup"), record.get("error"), flush=True)


if __name__ == "__main__":
    main()
