"""Single-device replacement for the frozen DINOv2 ViT-B/14 ADE20K linear training path."""

import torch
from types import MethodType
from body import backbone
from pixel import terms


class Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y, rows):
        value, acc, grad = terms(z, y, rows)
        ctx.save_for_backward(grad)
        ctx.mark_non_differentiable(acc)
        return value, acc

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, out, unused):
        (g,) = ctx.saved_tensors
        return g * out, None, None


def losses(self, seg_logit, seg_label):
    if (
        not self.training
        or seg_label.shape[1] != 1
        or seg_label.shape[-1] not in (512, 1024, 1536, 2048, 2560)
    ):
        raise ValueError("Expected a training batch at a tested crop size")
    value, acc = Pullback.apply(seg_logit, seg_label[:, 0], self._stripe)
    return dict(loss_ce=value, acc_seg=acc)


def attach_head(head, rows):
    loss = head.loss_decode
    if not (
        head.input_transform == "resize_concat"
        and list(head.in_index) in ([3], [0])
        and not head.align_corners
        and head.ignore_index == 255
        and head.num_classes == 150
        and head.sampler is None
        and head.dropout is None
        and head.resize_factors is None
        and loss.reduction == "mean"
        and loss.loss_weight == 1.0
        and loss.loss_name == "loss_ce"
        and not loss.avg_non_ignore
        and not loss.use_sigmoid
        and not loss.use_mask
        and loss.class_weight is None
    ):
        raise ValueError("Expected the published ADE20K linear loss and classification head")
    head._stripe = rows
    head.losses = MethodType(losses, head)


def install_training(segmentor, encoder, *, rows=8, compiled=True):
    """Call before the first update, on a fresh unwrapped single-GPU model."""
    if not (
        segmentor.training
        and not encoder.training
        and not any(p.requires_grad for p in encoder.parameters())
        and encoder.embed_dim == 768
        and len(encoder.blocks) == 12
        and encoder.patch_size == 14
        and not encoder.num_register_tokens
        and list(segmentor.decode_head.in_index) == [3]
        and next(encoder.parameters()).dtype == torch.float32
        and rows > 0
    ):
        raise ValueError("Requires the frozen DINOv2-B/14 and single-scale BNHead signature")
    attach_head(segmentor.decode_head, rows)
    segmentor.decode_head.in_index = [0]
    segmentor.backbone.forward = backbone(encoder, "last", compiled)
