"""Paired routed SiTU gradient and first Muon direction checks against FP32."""

import argparse
import json
from pathlib import Path

import torch

from rtx._nvfp4_mlp_reference import situ
from rtx.experimental_ms_eden_mlp import DEFAULT
from rtx.experimental_situ_moe import SiTUExpertSchedule

from .compare_situ_backward import capture
from .compare_situ_experts import build, sample
from .sparse_muon import direct


@torch.no_grad()
def reference(data, ids, inv, dy):
    x, gu, w, v = (t.float() for t in data)
    slots = x[ids]
    z, dg, du = situ(*(slots @ gu.mT).chunk(2, -1), DEFAULT)
    upstream = dy[ids]
    p = upstream @ w
    dr = (p * z).sum(-1)
    dd = upstream.mT @ (z * v[..., None])
    dp = torch.cat((p * v[..., None] * dg, p * v[..., None] * du), -1)
    dx = (dp @ gu).flatten(0, 1)[inv].sum(1)
    return dx, dp.mT @ slots, dd, dr


def directions(grads):
    # At zero momentum Nesterov contributes only a positive scalar. Keep
    # gate and up separate. Transpose down so the Gram is H by H throughout.
    g, w = grads[1:3]
    matrices = torch.cat((g.reshape(-1, w.shape[-1], g.shape[-1]), w.mT))
    return direct(matrices / matrices.norm(dim=(-1, -2), keepdim=True).clamp_min(1e-7))


def stats(test, ref):
    return torch.stack(
        (
            (test - ref).norm() / ref.norm(),
            (test * ref).sum() / (test.norm() * ref.norm()),
        )
    )


def evaluate(record, count, *, square=False):
    data, ids, inv, dy = sample(*record["shape"])
    plan = SiTUExpertSchedule(**record["plan"])
    results = {}
    arms = [("eden", 128), ("eden", 16), ("eden", 32), ("fused_mx", 128)]
    cases = ["normal", "sparse", "outlier"]
    if square:
        arms = [("eden", 16), ("square", 16), ("fused_mx", 128)]
        cases.append("weight_outlier")
    for arm, size in arms:
        torch.compiler.reset()
        fn = build(
            "eden" if arm == "square" else arm,
            ids,
            inv,
            plan,
            "hidden",
            size,
            square_weights=arm == "square",
        )
        f, b, _, grad = capture(fn, data, dy)
        key = f"rht{size}" if arm == "eden" else arm
        results[key] = {}
        for case in cases:
            if case == "weight_outlier":
                with torch.no_grad():
                    for w in data[1:3]:
                        w[:, ::32, ::64] *= 32
            rows = []
            for seed in range(9017, 9017 + count):
                torch.manual_seed(seed)
                with torch.no_grad():
                    data[0].normal_()
                    dy.normal_()
                    if case == "outlier":
                        dy[:, ::97] *= 16
                    if case == "sparse":
                        dy[torch.rand(len(dy), device="cuda") > 0.15] = 0
                f.replay()
                b.replay()
                ref = reference(data, ids, inv, dy)
                actual = tuple(v.float() for v in grad)
                rows.append(
                    torch.stack(
                        [
                            stats(x, r)
                            for x, r in zip(
                                (*actual, directions(actual)),
                                (*ref, directions(ref)),
                                strict=True,
                            )
                        ]
                    )
                )
            rows = torch.stack(rows)
            if not rows.isfinite().all():
                raise ArithmeticError(f"Nonfinite metric in {key} {case}")
            print(record["shape"], key, case, rows.mean(0).tolist(), flush=True)
            results[key][case] = rows.tolist()
        if square:
            with torch.no_grad():
                for w in data[1:3]:
                    w[:, ::32, ::64] /= 32
    return {"shape": record["shape"], "plan": record["plan"], "results": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--plans", type=Path, required=True)
    p.add_argument("--square", action="store_true")
    p.add_argument("--samples", type=int, default=8)
    args = p.parse_args()
    if args.samples < 1:
        p.error("Need positive sample count")
    torch.set_float32_matmul_precision("highest")
    report = {
        "weights_and_routes_seed": 711,
        "first_input_seed": 9017,
        "metrics": ["relative_l2", "cosine"],
        "outputs": ["dx", "gate_up", "down", "route", "muon_direction"],
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for record in json.loads(args.plans.read_text())["rows"]:
            report["rows"].append(evaluate(record, args.samples, square=args.square))
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
