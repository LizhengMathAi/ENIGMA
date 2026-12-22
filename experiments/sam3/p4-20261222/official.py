"""Build the upstream Hydra trainer. No reimplementation of model training or loss."""

from pathlib import Path
import tempfile
import os
import hashlib
import socket
from omegaconf import OmegaConf
from hydra.utils import instantiate
import sam3.train.trainer as original
from sam3.train.utils.train_utils import register_omegaconf_resolvers
import torch

ROOT = Path(os.environ["SAM3_CACHE"])
REV = "86ed77094094e5cabb16b0414ec60c5ba9ce0a0f"
SRC = ROOT / ("sam3-" + REV)
CFG = SRC / "sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml"


def settings(a, work):
    assert (
        hashlib.sha256(CFG.read_bytes()).hexdigest()
        == "9de90a95529669a6a01d3366ed660b6776522a0ddabcd65d6cbeddeefc3b193e"
    )
    register_omegaconf_resolvers()
    cfg = OmegaConf.load(CFG)
    if a.task == "masks":
        # Activate the segmentation alternative provided directly in the pinned file.
        alt = "\n".join(line.replace("  # ", "", 1) for line in CFG.read_text().splitlines()[107:154])
        alt = alt.replace(
            "sam3.losses.loss_fns.SemanticSegCriterion", "sam3.train.loss.loss_fns.SemanticSegCriterion"
        )
        cfg.roboflow_train.loss = OmegaConf.create(alt).loss
        cfg.scratch.enable_segmentation = True
    cfg.paths.bpe_path = str(SRC / "sam3/assets/bpe_simple_vocab_16e6.txt.gz")
    cfg.paths.roboflow_vl_100_root = str(ROOT / "data")
    cfg.paths.experiment_log_dir = work
    cfg.roboflow_train.supercategory = "dogs-jump"
    cfg.scratch.num_train_workers = 0
    cfg.launcher.gpus_per_node = 1
    cfg.trainer.mode = "train_only"
    cfg.trainer.meters = None
    cfg.trainer.data.val = None
    cfg.trainer.logging.tensorboard_writer.should_log = False
    cfg.trainer.model.load_from_HF = False
    if not a.fixture:
        weight = Path(os.environ.get("SAM3_PT", ROOT / "sam3.pt"))
        if not weight.is_file():
            raise FileNotFoundError(weight)
        from restore import check_weight

        check_weight(weight)
        cfg.trainer.model.checkpoint_path = str(weight)
    if a.strict:
        cfg.trainer.cuda = {"cudnn_benchmark": False, "cudnn_deterministic": True}
    return cfg


def trainer(a, report):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), LOCAL_RANK="0", WORLD_SIZE="1", RANK="0"
    )
    original.log_env_variables = (
        lambda: None
    )  # Upstream logging would include private environment variables.
    work = tempfile.TemporaryDirectory(dir=ROOT)
    cfg = settings(a, work.name)
    if a.strict:
        torch.use_deterministic_algorithms(True, warn_only=a.warn)
        if a.empty:
            allow_empty_grid()
    if a.fixture:
        tr = instantiate(cfg.trainer, _recursive_=False)
    else:
        from unittest.mock import patch
        from sam3 import model_builder

        load = model_builder._load_checkpoint

        def observe(module, keys):
            report["load"] = dict(
                missing=list(keys.missing_keys),
                unused=list(keys.unexpected_keys),
                tensors=len(module.state_dict()),
            )

        def checked(model, path):
            handle = model.register_load_state_dict_post_hook(observe)
            try:
                return load(model, path)
            finally:
                handle.remove()

        with patch.object(model_builder, "_load_checkpoint", checked):
            tr = instantiate(cfg.trainer, _recursive_=False)
        if report["load"]["missing"]:
            raise ValueError("Incomplete initialization, see load.missing in result")

    tr._private_logdir = work
    net = tr.model.module
    report.update(
        nparams=sum(p.numel() for p in net.parameters()),
        groups=len(tr.optim.optimizer.param_groups),
        rev=REV,
    )
    if a.fixture:
        # These are allocated with torch.empty and have no initializer without a checkpoint.
        enc = net.backbone.language_backbone.encoder
        with torch.no_grad():
            enc.positional_embedding.zero_()
            enc.text_projection.zero_()
    print("built", {k: v for k, v in report.items() if k != "load"}, flush=True)
    return tr


def allow_empty_grid():
    """Upstream CUDA op checks the flag even for an empty grid. No nonempty reduction is permitted."""
    f = torch.nn.functional
    native = f.grid_sample

    def checked(x, grid, *args, **kwargs):
        y = native(x, grid, *args, **kwargs)
        if y.grad_fn is not None:
            if grid.numel() != 0:
                raise RuntimeError(f"Nonempty grid {grid.shape}, cannot exempt.")

            def before(grad):
                assert grad[0].numel() == 0
                torch.use_deterministic_algorithms(False)

            def after(gi, go):
                torch.use_deterministic_algorithms(True)

            y.grad_fn.register_prehook(before)
            y.grad_fn.register_hook(after)
        return y

    f.grid_sample = checked
