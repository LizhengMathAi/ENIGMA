"""Load the upstream single-device step. Do not import unrelated MMCV binary operators."""

import sys
import types
from types import SimpleNamespace
from pathlib import Path
from copy import deepcopy
import logging
import cv2
import torch
import mmcv
import mmseg
import numpy as np
from mmcv.runner import PolyLrUpdaterHook, build_optimizer
from body import CACHE


def load_modules():
    # Skip only auto-registration of unused model families (e.g. compiled focal loss).
    def namespace(sub):
        name = "mmseg." + sub
        mod = types.ModuleType(name)
        mod.__path__ = [str(Path(mmseg.__file__).parent.joinpath(*sub.split(".")))]
        sys.modules[name] = mod
        owner, member = name.rsplit(".", 1)
        setattr(sys.modules[owner], member, mod)
        return mod

    namespace("models")
    namespace("models.decode_heads")
    namespace("models.segmentors")
    losses = namespace("models.losses")
    from mmseg.models.losses.accuracy import accuracy

    losses.accuracy = accuracy
    from mmseg.models.losses import cross_entropy_loss  # noqa:F401
    from mmseg.models.segmentors.encoder_decoder import EncoderDecoder  # noqa:F401
    import dinov2.eval.segmentation.models  # noqa:F401
    from mmseg.models.builder import build_segmentor
    from dinov2.eval.segmentation.hooks.optimizer import DistOptimizerHook

    namespace("datasets")
    from mmseg.datasets.pipelines import Compose

    return build_segmentor, DistOptimizerHook, Compose


build_segmentor, DistOptimizerHook, Compose = load_modules()
cv2.setNumThreads(1)
cfg = mmcv.Config.fromfile(str(CACHE / "config.py"))


def images(side, index):
    ops = deepcopy(cfg.data.train.pipeline)
    assert ops[2]["type"] == "Resize" and ops[3]["type"] == "RandomCrop" and ops[7]["type"] == "Pad"
    ops[2]["img_scale"] = (99999999, side)
    ops[3]["crop_size"] = (side, side)
    ops[7]["size"] = (side, side)
    transform = Compose(ops)
    state = np.random.get_state()
    items = []
    try:
        for j in (1, 2):
            np.random.seed(6122100 + index * 2 + j)
            stem = f"ADE_val_{j:08}"
            items.append(
                transform(
                    dict(
                        img_info=dict(filename=stem + ".jpg"),
                        ann_info=dict(seg_map=stem + ".png"),
                        img_prefix=str(CACHE),
                        seg_prefix=str(CACHE),
                        seg_fields=[],
                    )
                )
            )
    finally:
        np.random.set_state(state)
    return dict(
        img=torch.stack([a["img"].data for a in items]).contiguous().cuda(),
        gt_semantic_seg=torch.stack([a["gt_semantic_seg"].data for a in items]).contiguous().cuda(),
        img_metas=[a["img_metas"].data for a in items],
    )


def head(published):
    torch.manual_seed(209652396)
    net = build_segmentor(deepcopy(cfg.model))
    logging.disable(logging.INFO)
    try:
        net.init_weights()
    finally:
        logging.disable(logging.NOTSET)
    if published:
        obj = torch.load(CACHE / "linear.pth", map_location="cpu", weights_only=True)
        assert obj["meta"]["iter"] == 39999
        assert [tuple(v["exp_avg"].shape) for v in obj["optimizer"]["state"].values()] == [
            tuple(v.shape) for v in net.parameters()
        ]
        net.load_state_dict(obj["state_dict"], strict=True)
    assert [n for n, _ in net.named_parameters()] == [
        "decode_head." + k for k in ("conv_seg.weight", "conv_seg.bias", "bn.weight", "bn.bias")
    ]
    return net.cuda().train()


def runner(net, start):
    opt = build_optimizer(net, deepcopy(cfg.optimizer))
    h = deepcopy(cfg.lr_config)
    assert h.pop("policy") == "poly"
    scheduler = PolyLrUpdaterHook(**h)
    u = deepcopy(cfg.optimizer_config)
    assert u.pop("type") == "DistOptimizerHook"
    update = DistOptimizerHook(**u)
    run = SimpleNamespace(
        model=net,
        optimizer=opt,
        max_iters=cfg.runner.max_iters,
        iter=start,
        update=update,
        scheduler=scheduler,
    )
    scheduler.before_run(run)
    update.before_run(run)
    return run


def step(run, batch):
    run.scheduler.before_train_iter(run)
    run.outputs = run.model.train_step(batch, run.optimizer)
    run.update.after_train_iter(run)
    run.iter += 1
    return run.outputs["log_vars"]
