"""Compare Inductor and native Torch generation of the full SiTU draw tensor."""

from unittest.mock import patch

import torch

from rtx import experimental_situ_eden as eden

from .compare_eden_rng import aten_capture
from .compare_situ_mx import candidate, capture, inputs, measure, oracle, screen, speed
from .profile_eden_projection import trace
from .score_nvfp4_goal import score


def check(fn, graphs, args, dy, native_reference):
    differences = []
    peaks = eden._peaks

    def compiled_equalizer(x, gu, down, alpha, compiled, *rest):
        # Isolate only the RNG lowering. The compiled equalizer uses a
        # reciprocal multiply where the eager forward uses division.
        return peaks(x, gu, down, alpha, True, *rest)

    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            args[0].normal_()
            dy.normal_(std=0.01)
        state = torch.cuda.get_rng_state()
        with patch.object(eden, "_peaks", compiled_equalizer):
            y = fn(*args)
            grad = torch.autograd.grad(y, args, dy)
        end = torch.cuda.get_rng_state()
        # Independent compiled reference uses native ATen draws hoisted
        # into forward. Check against the candidate scheduled in backward.
        torch.cuda.set_rng_state(state)
        native_reference[0].replay()
        native_reference[1].replay()
        if not torch.equal(torch.cuda.get_rng_state(), end):
            raise ValueError("Reference advance mismatch")
        for arm in ("default", "aten"):
            g = graphs[arm]
            torch.cuda.set_rng_state(state)
            g[0].replay()
            if arm == "aten" and not torch.equal(state, torch.cuda.get_rng_state()):
                raise ValueError("Draw moved to forward")
            g[1].replay()
            torch.testing.assert_close(y, g[2], atol=0, rtol=0)
            after = torch.cuda.get_rng_state()
            if torch.equal(state, after):
                raise ValueError("No RNG consumption")
            if arm == "aten":
                if not torch.equal(after, end):
                    raise ValueError("Generator advance mismatch")
                per_grad = []
                for i, (r, v, c) in enumerate(
                    zip(grad, g[3], native_reference[3], strict=True)
                ):
                    torch.testing.assert_close(c, v, rtol=0, atol=0)
                    # The exposed row restore division can round differently
                    # in eager and Inductor. Require exact weight gradients.
                    if i:
                        torch.testing.assert_close(r, v, rtol=0, atol=0)
                    else:
                        torch.testing.assert_close(r, v, rtol=0.0078125, atol=0)
                    per_grad.append(
                        {
                            "different": int((r != v).sum()),
                            "max_abs": float((r - v).abs().max()),
                        }
                    )
                differences.append(per_grad)
            before = [v.clone() for v in g[3]]
            g[0].replay()
            g[1].replay()
            unchanged = [r.equal(v) for r, v in zip(before, g[3], strict=True)]
            if torch.equal(after, torch.cuda.get_rng_state()) or any(unchanged):
                raise ValueError(f"Frozen rounding {arm} {seed} {unchanged}")
            torch.cuda.set_rng_state(state)
            g[0].replay()
            g[1].replay()
            for r, v in zip(before, g[3], strict=True):
                torch.testing.assert_close(r, v, atol=0, rtol=0)

    return differences


def compare(row, draw):
    shape = row["shape"]
    args, _, _, dy = inputs(shape)
    ref = oracle(args, None, None, dy)
    cfg = row["arms"]["nv"]["config"]
    mx_idx = ("128x64", "64x64", "128x128").index(
        row["arms"]["mx"]["config"]["gate_tile"]
    )
    mx, _ = candidate("dense", "mx", {}, mx_idx, None, None)
    nv, _ = candidate("dense", "nv", cfg, 0, None, None, rotation_size=16)
    graphs = {}
    checks = {}
    for arm, cap, fn in (
        ("mx", capture, mx),
        ("default", capture, nv),
        ("aten", draw, nv),
    ):
        g = graphs[arm] = cap(fn, args, dy)
        checks[arm] = screen(g, ref)[1]
    differences = check(nv, graphs, args, dy, aten_capture(nv, args, dy))
    ab = measure(graphs, ("default", "aten"), 12)
    renamed = [
        [("mx" if label == "default" else "nv", *ms) for label, *ms in group]
        for group in ab["groups"]
    ]
    ab["ratios"], ab["speedup"] = speed(renamed)
    pair = measure({"mx": graphs["mx"], "nv": graphs["aten"]}, ("mx", "nv"), 12)
    ratios, sp = speed(pair["groups"])
    print(shape, ab["speedup"], sp, flush=True)
    result = {
        "shape": shape,
        "config": cfg,
        "mx_index": mx_idx,
        "within_nv": ab,
        "ratios": ratios,
        "speedup": sp,
        "checks": checks,
        "compiled_exact_seeds": [711, 712, 713],
        "eager_difference": differences,
        **pair,
    }
    result["scorecard"] = list(score("denserng", result))
    result["nodes"] = {key: trace(graphs[key]) for key in ("default", "aten")}
    return result
