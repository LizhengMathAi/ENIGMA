"""Full-state errors for DiT. Reductions and both weight differences use FP64."""
import math

import torch


SLOTS = ("weight", "grad", "exp_avg", "exp_avg_sq", "optimizer_step")
EXACT = ("optimizer_step", "lr", "buffer")


def _category(key):
    if key in ("prediction", "loss", "lr"):
        return key
    if key.startswith("buffer."):
        return "buffer"
    name, _, slot = key.rpartition(".")
    if name and slot in SLOTS:
        return slot
    raise ValueError(f"Unknown snapshot key {key!r}")


def _validate(actual, reference, previous, previous_reference):
    if actual.keys() != reference.keys():
        raise ValueError(f"Snapshot keys differ: {actual.keys() ^ reference.keys()}")
    categories = {key: _category(key) for key in actual}
    slots = set(SLOTS)
    if "grad" not in categories.values():
        slots.remove("grad")
    required = slots | {"prediction", "loss", "buffer", "lr"}
    missing = required.difference(categories.values())
    if missing:
        raise ValueError(f"Missing categories: {missing}")
    weights = {k for k, kind in categories.items() if kind == "weight"}
    for old in (previous, previous_reference):
        old_weights = {k for k in old if k.endswith(".weight") and not k.startswith("buffer.")}
        if old_weights != weights:
            raise ValueError(f"Previous weights differ: {weights ^ old_weights}")
    device = actual["prediction"].device
    for key, kind in categories.items():
        a, b = actual[key], reference[key]
        if a.shape != b.shape or a.numel() == 0 or a.device != device or b.device != device:
            raise ValueError(f"Invalid shape or device at {key}")
        if kind not in EXACT and (not a.is_floating_point() or not b.is_floating_point()):
            raise ValueError(f"Expected floating point data at {key}")
        if kind in ("lr", "loss", "optimizer_step") and a.numel() != 1:
            raise ValueError(f"Expected scalar at {key}")
        if kind in SLOTS:
            prefix = key.rsplit(".", 1)[0]
            if kind == "weight":
                for slot in slots:
                    if f"{prefix}.{slot}" not in actual:
                        raise ValueError(f"Missing {slot} at {prefix}")
                for old, new in ((previous[key], a), (previous_reference[key], b)):
                    if old.shape != new.shape or old.device != device or old.dtype != new.dtype:
                        raise ValueError(f"Weight metadata changed at {key}")
            weight = actual.get(f"{prefix}.weight")
            if weight is None or (kind != "optimizer_step" and a.shape != weight.shape):
                raise ValueError(f"Inconsistent parameter state at {key}")
    return categories


def _summary(rows):
    """Combine by element count and sum of squares, including across seeds/steps."""
    n = sum(row["n"] for row in rows)
    err = math.fsum(row["squared_error"] for row in rows)
    ref = math.fsum(row["squared_reference"] for row in rows)
    worst = max(rows, key=lambda row: row["max_abs"])
    out = dict(n=n, tensors=sum(row["tensors"] for row in rows),
               squared_error=err, squared_reference=ref, rms=math.sqrt(err / n),
               relative_l2=math.sqrt(err / ref) if ref else (None if err else 0.0),
               max_abs=worst["max_abs"], worst_tensor=worst["worst_tensor"])
    if "zero_count" in rows[0]:
        for name in ("zero_count", "reference_zero_count", "lost_nonzero_count"):
            out[name] = sum(row[name] for row in rows)
        out["zero_fraction"] = out["zero_count"] / n
        out["reference_zero_fraction"] = out["reference_zero_count"] / n
        nonzero = n - out["reference_zero_count"]
        out["lost_nonzero_fraction"] = out["lost_nonzero_count"] / nonzero if nonzero else None
    return out


@torch.no_grad()
def compare(actual, reference, previous, previous_reference):
    """Compare two trajectories at one step. Only the old weights are needed.

    delta compares each path's actual writeback to its own preceding value.
    Relative L2 for a zero reference is 0 on exact agreement and None otherwise.
    """
    categories = _validate(actual, reference, previous, previous_reference)
    labels, values = [], []
    zeros = actual["loss"].new_zeros((), dtype=torch.float64)

    def record(key, kind, a, b):
        diff = a - b
        stats = [diff.square().sum(), b.square().sum(), diff.abs().amax()]
        if kind == "delta":
            za, zb = a == 0, b == 0
            stats.extend((za.sum(), zb.sum(), (za & ~zb).sum()))
        elif kind in EXACT:
            # Check the original dtypes too, including integer counters above
            # the largest consecutive integer representable by FP64.
            stats.extend(((actual[key] != reference[key]).any(), zeros, zeros))
        else:
            stats.extend((zeros, zeros, zeros))
        labels.append((key, kind, a.numel()))
        values.append(torch.stack(stats))

    for key, kind in categories.items():
        a, b = actual[key].double(), reference[key].double()
        record(key, kind, a, b)
        if kind == "weight":
            record(key, "delta", a - previous[key].double(), b - previous_reference[key].double())

    groups = {}
    # Synchronize once. A NaN or infinity in either path also makes one of
    # the sums of squares nonfinite, including for the preceding weights.
    for (key, kind, n), stats in zip(labels, torch.stack(values).tolist()):
        err, ref, peak, za, zb, lost = stats
        if not all(map(math.isfinite, stats)):
            raise ValueError(f"Nonfinite {kind} at {key}")
        if kind in EXACT and (peak != 0 or za):
            raise ValueError(f"Exact state mismatch at {key}: {peak}")
        row = dict(n=n, tensors=1, squared_error=err, squared_reference=ref,
                   max_abs=peak, worst_tensor=key)
        if kind == "delta":
            row.update(zero_count=int(za), reference_zero_count=int(zb),
                       lost_nonzero_count=int(lost))
        groups.setdefault(kind, []).append(row)
    return {kind: _summary(rows) for kind, rows in groups.items()}


def pool(records):
    """Aggregate full compare() reports without averaging per-step ratios."""
    records = list(records)
    if not records or any(row.keys() != records[0].keys() for row in records):
        raise ValueError("Expected nonempty comparisons with identical categories")
    return {kind: _summary([row[kind] for row in records]) for kind in records[0]}
