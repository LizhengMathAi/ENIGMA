"""OOM control. Retain upstream CUDA/ATen interpolation and VJP for each image."""

import torch
import torch.nn.functional as F
from types import MethodType


class PerImage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y):
        losses, hits, grads = [], [], []
        for b in range(len(z)):
            with torch.enable_grad():
                a = z[b : b + 1].detach().requires_grad_()
                label = y[b : b + 1]
                h = F.interpolate(a, size=label.shape[-2:], mode="bilinear", align_corners=False)
                v = F.cross_entropy(h, label, ignore_index=255, reduction="none")
                hits.append(h.detach().topk(1, dim=1)[1][:, 0].eq(label))
                grads.append(torch.autograd.grad(v, a, torch.full_like(v, 1 / y.numel()))[0])
                losses.append(v.detach())
                del a, h, v
        ctx.save_for_backward(torch.cat(grads))
        eps = torch.finfo(torch.float32).eps
        mask = y != 255
        hit = torch.cat(hits)[mask]
        acc = (hit.float().sum().view(1) + eps) * (100.0 / (hit.numel() + eps))
        ctx.mark_non_differentiable(acc)
        return torch.cat(losses).mean(), acc

    @staticmethod
    def backward(ctx, scalar, unused):
        return ctx.saved_tensors[0] * scalar, None


def losses(self, seg_logit, seg_label):
    loss, acc = PerImage.apply(seg_logit, seg_label[:, 0])
    return dict(loss_ce=loss, acc_seg=acc)


def install(net, enc):
    from body import backbone

    net.backbone.forward = backbone(enc, "all")
    net.decode_head.losses = MethodType(losses, net.decode_head)
