"""Matched compiled QKV stage from the dense fullgraph experiments."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch._inductor import config

from . import profile_tail_fullgraph as full
from . import tail_prenorm as pre
from . import tail_prenorm_dw as dw
from .compare_fused_situ_eden import capture, measure

perf = full.perf


def run_case(layout, m, mode, spec):
    k = layout.width
    torch.manual_seed(1714)

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    args = tuple(
        t.bfloat16().requires_grad_()
        for t in (rand(m, k) * 0.4, 1 + rand(k) * 0.1, rand(3 * k, k) * 0.02)
    )
    dy = (rand(m, 3 * k) * 0.01).bfloat16()
    key = pre.config(mode, spec, m, k)
    proj = perf.layers.Projection(
        torch.nn.Linear(k, 3 * k, bias=False, device="meta"), mode, spec, m
    )
    proj.weight = torch.nn.Parameter(args[-1])
    args = (*args[:-1], proj.weight)

    def original(x, g, w):
        return proj(perf.layers.normalized(x, g, 1e-6))

    def separate(x, g, w):
        return proj(pre._Norm.apply(x, g, w, "base")[0])

    def dual(x, g, w):
        return pre.fused(x, g, w, spec, key)

    def early(x, g, w):
        return dw.project(x, g, w, spec, True)

    def late(x, g, w):
        return dw.project(x, g, w, spec, False)

    hint = full.BackwardDraws(layout, m)
    hint.expected = ((256 + 3 * m * k // 8,),)
    saved = {}

    def record(name, fn):
        def observe(t):
            if torch.cuda.is_current_stream_capturing():
                saved.setdefault(name, []).append(
                    [list(t.shape), str(t.dtype), t.data_ptr() in inputs]
                )
            return t

        inputs = {t.data_ptr() for t in args}
        with torch.autograd.graph.saved_tensors_hooks(observe, lambda t: t):
            return capture(fn, args, dy)

    with config.patch(
        fallback_random=True, emulate_precision_casts=True, joint_custom_pre_pass=hint
    ):
        arms = {
            name: record(name, fn)
            for name, fn in (
                ("original", original),
                ("separate", separate),
                ("dual", dual),
                ("early", early),
                ("late", late),
            )
        }
    print("SAVED", mode, saved, flush=True)
    for name in ("early", "late"):
        if any(
            shape == [m, k] and not alias and dtype == "torch.bfloat16"
            for shape, dtype, alias in saved[name]
        ):
            raise ValueError("Found saved normalized BF16")
        if (
            sum(
                shape == [m] and dtype == "torch.float32"
                for shape, dtype, _ in saved[name]
            )
            != 1
        ):
            raise ValueError("Missing inverse RMS")
        if any(
            shape == [k, m if mode == "mx" else m // 2] for shape, _, _ in saved[name]
        ) != (name == "early"):
            raise ValueError("Unexpected saved dW operand")
    checks = []
    for seed in (1715, 1716):
        torch.manual_seed(seed)
        with torch.no_grad():
            args[0].copy_(rand(m, k) * 0.4)
            args[2].copy_(rand(3 * k, k) * 0.02)
            dy.copy_(rand(m, 3 * k) * 0.01)
        outputs = {}
        for name, (f, b, y, grads) in arms.items():
            torch.cuda.manual_seed(seed)
            f.replay()
            b.replay()
            outputs[name] = (y, *grads, torch.cuda.get_rng_state())
        for path in ("early", "late"):
            for i, (a, b) in enumerate(
                zip(outputs[path], outputs["separate"], strict=True)
            ):
                if not torch.equal(a, b):
                    raise ValueError(
                        (
                            mode,
                            path,
                            "changed result",
                            i,
                            torch.count_nonzero(a != b).item(),
                        )
                    )
        result = {}
        for label, a, b, c in zip(
            ("y", "x", "gain", "weight", "rng"),
            outputs["original"],
            outputs["separate"],
            outputs["dual"],
            strict=True,
        ):
            if not torch.equal(b, c) or not torch.isfinite(c).all():
                raise ValueError(
                    (label, "pack changed result", torch.count_nonzero(b != c).item())
                )
            if label == "rng":
                if not torch.equal(a, c):
                    raise ValueError("Changed RNG")
            else:
                a, c = a.detach(), c.detach()
                result[label] = float((c.float() - a.float()).norm() / a.float().norm())
        checks.append(result)
    print(mode, "checks", checks, flush=True)
    return {
        "spec": spec,
        "rel_l2": checks,
        "exact_separate": True,
        "saved": saved,
        "timings": {
            baseline: measure(arms, (baseline, "late"), replays=32)
            for baseline in ("original", "dual", "early")
        },
    }


def run(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    ref = full.report.read(reference)
    if ref["board"] != perf.job.board():
        raise ValueError("Changed board")
    cfg = ref["setup"]
    result = {
        "board": ref["board"],
        "layout": cfg["layout"],
        "m": cfg["batch"] * 512,
        "reference": sha256(reference.read_bytes()).hexdigest(),
        "source": sha256(
            Path(__file__).read_bytes()
            + Path(pre.__file__).read_bytes()
            + Path(dw.__file__).read_bytes()
        ).hexdigest(),
        "models": {},
    }
    for mode in ref["models"]:
        plan = ref["models"][mode]["plans"]["qkv"]
        spec = plan["specs"][plan["index"]]
        result["models"][mode] = run_case(
            perf.layers.Layout(**cfg["layout"]),
            result["m"],
            mode,
            tuple(spec) if isinstance(spec, list) else spec,
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
