"""Screen the D512 gate/up grid on frozen trained states and a common batch."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import dense_gate_grid as src
from . import measure_down_operands as probe
from .trace_situ_chain import jac

eden = src.eden
train = probe.train
CASES = {k: (k, k) for k in src.GRIDS}
CASES.update(x_near=("near", "native"), g_near=("native", "near"))


def pairs(pre):
    m, h2 = pre.shape
    return (
        pre.view(m // 8, h2 // 16, 8, 8, 2)
        .transpose(1, 2)
        .reshape(m, h2 // 2, 2)
        .float()
        .unbind(-1)
    )


@torch.no_grad()
def local(layer, x, dy):
    x = x.flatten(0, 1).contiguous()
    dy = dy.reshape_as(x).float()
    g, w = layer.gate_up_proj.weight, layer.down_proj.weight
    plan = eden._DenseRotationPlan(
        **{k: getattr(layer.plan, k) for k in eden._DENSE_FIELDS}
    )
    cap = src.base._Capture()
    baseline = eden._SiTU.forward(cap, x, g, w, 0.5, plan, False, None)
    x32, g32, w32 = x.float(), g.float(), w.float()
    gold = x32 @ g32.T
    gold_pair = gold.chunk(2, 1)
    gold_y = probe.situ_glu(*gold_pair) @ w32.T
    j = jac(gold_pair)
    dz = (dy @ w32).repeat(1, 2)
    dx = (j * dz) @ g32
    dg = (j * dz).T @ x32
    r, rg, _, factors = src.prepare(x, g, w)
    down = cap.saved[8:11]
    assert torch.equal(cap.saved[0], r)
    rows = {}
    for name, (xgrid, ggrid) in CASES.items():
        a, b, pre, q, s = src.gate(x, g, r, rg, factors, plan, xgrid, ggrid)
        z = q, s, factors[2:3]
        y = eden._mm(
            z, down, plan.gate_warps, k128=plan.down_k128, factors=factors[2:]
        )[0]
        if name == "native":
            for t, u in zip((pre, *a, *b, *down, *z), cap.saved[1:], strict=True):
                assert torch.equal(t.view(torch.uint8), u.view(torch.uint8))
            assert torch.equal(baseline, y)
        pg, pu = pairs(pre)
        local_j = jac((pg, pu))
        v = local_j * dz
        rows[name] = torch.stack(
            [
                probe.relative(torch.cat((pg, pu), 1), gold),
                probe.relative(local_j, j),
                probe.relative(v @ g32, dx),
                probe.relative(v.T @ x32, dg),
                probe.relative(y.float(), gold_y),
                (torch.cat((pg, pu), 1) * gold).sum() / gold.square().sum(),
            ]
        )
    vals = torch.stack(list(rows.values()))
    assert torch.isfinite(vals).all()
    output = {
        k: dict(zip(("pre", "jac", "dx", "dg", "out", "gain"), v, strict=True))
        for k, v in zip(rows, vals.tolist(), strict=True)
    }
    return {
        "variants": output,
        "nn_local": output["native"]["jac"],
        "both_local": output["near"]["jac"],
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
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(probe, "local", local),
    ):
        for seed in args.seeds:
            result = probe.run(args.opt, seed)
            for row in result["rows"]:
                del row["nn_local"], row["both_local"]
            for p in map(Path, (__file__, src.__file__, jac.__code__.co_filename)):
                result["source"][p.name] = sha256(p.read_bytes()).hexdigest()
            with (args.out / f"grid_{args.opt}{seed}.json").open("x") as f:
                json.dump(result, f, allow_nan=False)
