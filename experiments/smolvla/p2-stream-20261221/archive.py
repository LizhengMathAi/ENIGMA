"""Local imports from the six earlier SmolVLA trials within this archive."""

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "p2-cross-20261221"))
from bootstrap import init, bench, build, vision, measure, rewrite  # noqa: E402,F401
from training import install_training as history  # noqa: E402,F401
from contractions import expand  # noqa: E402,F401
from extract import capture  # noqa: E402,F401
import trial  # noqa: E402,F401

CFG = (128, 128, 32, 1, 4, 3)
INDEX = 53


def full(b, layer=0):
    """Real rows of the first view. Stop at the selected projection before its first multiply."""
    import torch

    net = build()
    history(net, batch=b)
    batch = bench.inputs(net, b, INDEX)
    key = next(iter(net.config.image_features))
    vals = []

    class Done(Exception):
        pass

    previous = rewrite.expand

    def save(x, w, bias, cfg):
        if len(vals) == layer:
            vals.append(x.clone())
            raise Done
        vals.append(None)
        return previous(x, w, bias, cfg)

    rewrite.expand = save
    try:
        with torch.no_grad():
            net.model.vlm_with_expert.embed_image(batch[key])
    except Done:
        pass
    finally:
        rewrite.expand = previous
    x = vals[-1]
    assert x.shape == (b, 1024, 768)
    unit = vision(net).encoder.layers[layer].mlp
    u, a, v, c = unit.fc1.weight, unit.fc1.bias, unit.fc2.weight, unit.fc2.bias
    info = dict(
        source="pretrained",
        batch=b,
        layer=layer,
        index=INDEX,
        inputs=bench.digest(batch.items()),
        x=bench.digest([("x", x)]),
        weights=bench.digest(zip("uavc", [u, a, v, c])),
    )
    return (x.view(-1, 768), u, a, v, c), info


# Previous adapters prepend their own directories during import. Pin the two most recent
# folders again to resolve the correct research and guard entry points in new trials.
sys.path[:0] = [str(Path(__file__).resolve().parent), str(BASE / "p2-cross-20261221")]
