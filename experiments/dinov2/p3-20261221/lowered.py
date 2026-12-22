"""Extra comparator. Compile the original resize and unreduced cross entropy as well."""

import torch
import torch.nn.functional as F
from types import MethodType
import official  # noqa: F401
from mmseg.models.losses.accuracy import accuracy


def compute(z, y):
    h = F.interpolate(z, size=y.shape[2:], mode="bilinear", align_corners=False)
    loss = F.cross_entropy(h, y[:, 0], ignore_index=255, reduction="none").mean()
    return loss, h.detach()


def install(net, enc):
    from body import backbone

    loss_fn = torch.compile(compute, dynamic=False, fullgraph=True)

    def losses(self, seg_logit, seg_label):
        value, h = loss_fn(seg_logit, seg_label)
        return dict(loss_ce=value, acc_seg=accuracy(h, seg_label[:, 0], ignore_index=255))

    net.backbone.forward = backbone(enc, "all")
    net.decode_head.losses = MethodType(losses, net.decode_head)
