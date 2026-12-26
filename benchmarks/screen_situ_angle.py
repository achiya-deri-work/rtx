"""Same-state directional error for actual packed SiTU backward products."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import measure_down_operands as probe
from . import situ_angle as angle
from .trace_situ_chain import jac

train = probe.train
eden = probe.eden


def metrics(test, ref):
    x = test.float()
    xx, yy, xy = x.square().sum(), ref.square().sum(), (x * ref).sum()
    return torch.stack(
        ((x - ref).norm() / yy.sqrt(), 1 - xy / (xx * yy).sqrt(), (xx / yy).sqrt())
    )


def local(layer, x, dy):
    x = x.flatten(0, 1).contiguous().requires_grad_()
    dy = dy.reshape_as(x).contiguous()
    g, w = layer.gate_up_proj.weight, layer.down_proj.weight
    with torch.no_grad():
        xs, gs, ws, ys = [t.float() for t in (x, g, w, dy)]
        raw = (xs @ gs.T).chunk(2, 1)
        a = jac(raw) * (ys @ ws).repeat(1, 2)
        refs = (a @ gs, a.T @ xs, ys.T @ probe.situ_glu(*raw))
    y = eden.situ_eden(x, g, w, schedule=layer.plan, rotation_size=16)
    state = torch.cuda.get_rng_state()
    rows = {}
    for mode in angle.GRIDS:
        torch.cuda.set_rng_state(state)
        with angle.use(mode):
            grads = torch.autograd.grad(y, (x, g, w), dy, retain_graph=True)
        if mode == "nn":
            after = torch.cuda.get_rng_state()
        else:
            assert torch.equal(after, torch.cuda.get_rng_state())
        rows[mode] = torch.stack(
            [metrics(q, r) for q, r in zip(grads, refs, strict=True)]
        )
    data = torch.stack(list(rows.values()))
    assert data.isfinite().all()
    return {
        "variants": dict(zip(rows, data.tolist(), strict=True)),
        "nn_local": rows["nn"][1, 0].item(),
        "both_local": rows["pair"][1, 0].item(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    assert not torch.backends.cuda.matmul.allow_tf32
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(probe, "local", local):
        for seed in args.seeds:
            result = probe.run(args.opt, seed)
            for path in map(Path, (__file__, angle.__file__, jac.__code__.co_filename)):
                result["source"][path.name] = sha256(path.read_bytes()).hexdigest()
            with (args.out / f"screen_{args.opt}{seed}.json").open("x") as f:
                json.dump(result, f, allow_nan=False)
