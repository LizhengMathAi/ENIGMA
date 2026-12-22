"""Read-only tensor checks. Nothing here runs inside a timed update."""

import hashlib


def tensors(values):
    """Hash shapes, dtypes and exact bytes in bounded transfers, including bfloat16."""
    import torch

    h = hashlib.sha256()
    for value in values:
        h.update(str((value.dtype, tuple(value.shape))).encode())
        for chunk in value.detach().reshape(-1).split(2**20):
            h.update(chunk.contiguous().cpu().view(torch.uint8).numpy())
    return h.hexdigest()


def wan(job, case):
    feed = job.feeds[case]
    inputs = []
    for fields, text in feed.rows:
        inputs.append(tensors([*(fields[key] for key in sorted(fields)), text]))
    return {
        "initial": tensors(job.initial),
        "inputs": {"batches": inputs, "seed": feed.seed, "offset": feed.offset},
        "final": {key: tensors(values) for key, values in job.state(case).items()},
    }
