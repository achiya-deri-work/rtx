"""Compare dense and routed SiTU changes at fixed E32 training precision."""

import argparse
import json
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_situ_eden as eden

from . import compare_sequence_history as job

original = eden._run_product


@contextmanager
def pack_rotary(tiles):
    from types import MethodType

    from . import e32_rotary as rotary

    original_build = job.study.build
    compiler = rotary.RotaryRounding(fit_qk=True)

    def install(cfg, precision):
        model = original_build(cfg, precision)
        for layer in model.layers:
            att = layer.self_attn
            proj = att.qkv_proj
            assert proj.dx_fit == "qk" and len(proj._training_plans) == 1
            plan = next(iter(proj._training_plans.values())).config
            assert not plan.prepack and plan.parallel in ("dx_first", "dw_first")
            proj.plan = (plan.fwd, plan.dx, plan.dw, plan.parallel)
            att.qk_tiles = tiles
            att.forward = MethodType(rotary._packed_attention, att)
        return model

    with (
        patch.object(job.study, "build", install),
        patch.object(job.study, "ProjectionScaleRounding", return_value=compiler),
    ):
        yield compiler


def run(board, keys, reverse, *, variants=None, shared_products=None):
    a, ids, ref, meta, plan = job.study.setup(board, 741)
    raw = (
        job.base.archive.CONTROL.parent / "out_mean" / f"{a.opt}741.json"
    ).read_bytes()
    control = json.loads(raw)
    assert meta == control["meta"] and plan == control["plan"]
    captured = {}

    def create(name):
        if variants is None:
            return build(name, name, False)
        from rtx import _routing_hard as hard

        key, stride, corrected = variants[name]
        make = fused if name.startswith("tile") else build
        if stride == 2048:
            assert hard._quota_stride(32768, 32, 4, True, 4, 256, True) == stride
            return make(name, key, corrected)
        calls = 0

        def bind(m, e, k, segmented, items, threads, early):
            nonlocal calls
            assert (m, e, k, segmented, items, threads, early) == (
                32768,
                32,
                4,
                True,
                4,
                256,
                True,
            )
            calls += 1
            return stride

        with patch.object(hard, "_quota_stride", bind):
            arm = make(name, key, corrected)
        assert calls >= a.depth, (name, calls)
        return arm

    def fused(name, key, corrected):
        with pack_rotary(int(name[-1])) as compiler:
            arm = build(name, key, corrected)
        assert compiler.counts["rotary"] == a.depth
        captured[name]["rewrites"] = dict(compiler.counts)
        return arm

    def build(name, key, corrected):
        if key == "mx":
            return job.capture(a, ids, ref, "mx_stage")
        cfg = copy(a)
        shared = dict(cfg.tuning["sharednv"])
        if key in ("share", "overlap", "scan", "joint"):
            cfg.share_input = "scan" if key == "scan" else "codes"
            cfg.shared_early_quarters = 4 if key == "share" else 0
        if key in ("shared", "both", "all", "joint"):
            shared["gate_path"] = "pairs"
        if key in ("pack", "all"):
            shared["joint_pack"] = "x4"
        if corrected:
            assert shared["adjoint_path"] == "paired_evict"
            shared["adjoint_path"] = "paired_corrected"
        if shared_products and name in shared_products:
            shared.update(shared_products[name])
        cfg.tuning = dict(cfg.tuning, sharednv=shared)
        calls = []

        def select(*args, **kw):
            if args[6].startswith("gate_"):
                calls.append((args[6], args[9]))
                if key in ("routed", "both", "all", "joint") and args[9] == 32:
                    assert args[6] == "gate_tma_row"
                    args = (*args[:6], "gate_pairs_row", *args[7:])
            return original(*args, **kw)

        with patch.object(eden, "_run_product", select):
            arm = job.capture(cfg, ids, ref, "nv_stage")
        assert {c[1] for c in calls} == {1, 32}, calls
        captured[name] = {
            "shared": vars(arm.model.layers[0].mlp.shared_schedule),
            "calls": len(calls),
            "input": arm.model.layers[0].mlp.share_input,
            "early": arm.model.layers[0].mlp.shared_early_quarters,
            "routed": key in ("routed", "both", "all", "joint"),
        }
        print(name, captured[name], flush=True)
        return arm

    def validate(arms):
        out = {}
        for key, arm in arms.items():
            history = control["history"]["mx" if key.startswith("mx") else "qko_dx"]
            assert arm.history == history[: arm.cursor], (key, arm.cursor)
            out[key] = arm.check(ids[a.steps :])
        for key, arm in arms.items():
            base = "mx" if key.startswith("mx") else "nv"
            if base == "nv" and base not in arms and "nv_side_direct_count" in arms:
                base = "nv_side_direct_count"
            if base == "mx" and base not in arms and "mx_side_count" in arms:
                base = "mx_side_count"
            if key != base and base in arms:
                assert out[key] == out[base] and torch.equal(arm.rng, arms[base].rng)
                job.base.archive.job.equal(arm.opt.state(), arms[base].opt.state())
        return out

    labels = ["mx", "nv", *keys] if variants is None else list(variants)
    result = job.base.timing.interleave(labels, reverse, create, validate)
    if variants is not None:
        result["variants"] = variants
    return dict(
        result,
        meta=meta,
        plans=captured,
        reverse=reverse,
        archive=sha256(raw).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument(
        "keys",
        nargs="+",
        choices=(
            "shared",
            "routed",
            "both",
            "pack",
            "all",
            "share",
            "overlap",
            "scan",
            "joint",
        ),
    )
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(args.board, args.keys, bool(args.board) ^ args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
