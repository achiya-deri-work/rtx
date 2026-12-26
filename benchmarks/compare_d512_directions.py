"""Forward and backward timing for the D512 decoder layers and E32 expert bank."""

import argparse
import gc
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_mx as pair
from . import compare_situ_one_pass as moe
from . import profile_tail_thorough as frozen

perf, space, full = frozen.perf, frozen.space, frozen.study.full
ROOT = full.report.ROOT / "thorough"
ROLES = ("qkv", "out", "situ", "experts")


def dense_fn(mode, role, p, ref, m):
    spec = space.spec(p, mode, role)
    if role == "qkv":
        return lambda x, g, w: space.dw.project(x, g, w, spec)
    if role == "situ":
        plan = (
            spec if mode == "mx" else space.nv_plan(p, frozen.study.selected(ref, "nv"))
        )
        return lambda x, g, gu, w: space.situ.project(x, g, gu, w, plan)
    if mode == "mx":
        f, b = space.mx_linear(p, m, 512, 512)
        return lambda x, w: space.pre.fp8.mxfp8_linear(
            x, w, autotune=False, dynamic_config=f, backward_config=b
        )
    f, dx, dw, order = spec
    return lambda x, w: space.layers.direct_projection(
        x, w, fwd=f, dx=dx, dw=dw, parallel=order
    )


def float_reference(role, args, dy):
    def norm(x, g):
        return (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
            * g.float()
        )

    if role == "out":
        y = args[0].float() @ args[1].float().T
    else:
        y = norm(*args[:2]) @ args[2].float().T
        if role == "situ":
            y = pair.situ_glu(*y.chunk(2, -1), 4.0, 25.0) @ args[3].float().T
    return y.detach(), *torch.autograd.grad(y, args, dy)


def run_role(role, ref, plans):
    cfg = ref["setup"]
    m = cfg["batch"] * 512
    layout = perf.layers.Layout(**cfg["layout"])
    if layout != perf.layers.Layout() or m not in (8192, 16384, 32768):
        raise ValueError("Expected D512, H1280")
    labels = ("mx", "nv")[:: -1 if cfg["reverse"] else 1]
    arms = {}
    meta = {}
    if role == "experts":
        shape = (32, m // 8, 4, 512, 128)
        args, ids, inv, dy = pair.inputs(shape)
        _, nv, mx, row = moe.config(0)
        meta.update(shape=shape, nv=row["nv"], mx=row["mx"])
        reference = pair.oracle(args, ids, inv, dy)
    else:
        args, _, (dy,) = frozen.tuning.inputs("mx", role, m, 512, 1280, 873)
        reference = float_reference(role, args, dy)
    checks = {}
    for mode in labels:
        torch.compiler.reset()
        torch.manual_seed(321)
        if role == "experts":

            def op(x, g, w, v, key=mode):
                return moe.dynamic(
                    key, mx if key == "mx" else nv, x, g, w, (ids, v, inv)
                )

            patch = nullcontext()
            dispatch = nullcontext()
        else:
            op = dense_fn(mode, role, plans[mode][role], ref, m)
            hint = full.BackwardDraws(layout, m)
            idx = {"situ": 0, "out": 1, "qkv": 2}[role]
            hint.expected = hint.expected[idx : idx + 1]
            patch = config.patch(
                fallback_random=True,
                emulate_precision_casts=True,
                joint_custom_pre_pass=hint,
            )
            dispatch = space.dispatch(plans)
        with patch, dispatch:
            arms[mode] = pair.capture(op, args, dy)
        torch.manual_seed(321)
        checks[mode] = pair.screen(arms[mode], reference)
    del reference
    perf.devices.observe()
    result = pair.measure(arms, labels, replays=12)
    ratios, medians = pair.speed(result["groups"])
    limits = (1.35, 1.2 if role in ("qkv", "out") else 1.35)
    floor = [min(v) for v in zip(*ratios, strict=True)]
    passed = [a >= b for a, b in zip(floor[:2], limits, strict=True)]
    print("PHASES", role, m, medians, floor, passed, flush=True)
    return dict(
        role=role,
        tokens=m,
        checks=checks,
        experts=meta,
        ratios=ratios,
        speed=medians,
        minimum=floor,
        passed=passed,
        after=perf.devices.observe(),
        **result,
    )


def run(reference, dest, roles):
    ref, plans, hashes = frozen.load(reference, ROOT / "trials" / reference.stem)
    if ref["board"] != perf.job.board():
        raise ValueError("Changed GPU")
    dest.mkdir(parents=True, exist_ok=True)
    for role in roles:
        file = dest / f"{reference.stem}-{role}.json"
        identity = {
            "reference": frozen.digest(reference),
            "source": frozen.digest(Path(__file__)),
            "board": ref["board"],
            "torch": str(torch.__version__),
            "trials": hashes,
            "dependencies": {
                p.name: frozen.digest(p)
                for p in (
                    Path(pair.__file__),
                    Path(moe.__file__),
                    Path(pair.capture.__code__.co_filename),
                    Path(pair.measure.__code__.co_filename),
                    Path(moe.dynamic.__code__.co_filename),
                    Path(moe.moe.__file__),
                )
            },
        }
        if file.exists():
            if json.loads(file.read_text())["identity"] != identity:
                raise ValueError("Stale timings")
            continue
        row = run_role(role, ref, plans)
        with file.open("x") as f:
            json.dump(dict(identity=identity, **row), f, indent=1, allow_nan=False)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=ROLES)
    a = parser.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.reference, a.dest, a.roles)
