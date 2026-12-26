"""Screen shared H512 SiTU and projection training schedules for the H128 study."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch

from benchmarks import tail_thorough as tt
from benchmarks.compare_situ_published_model import settings
from benchmarks.tune_tail_thorough import errors, replay, timed
from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_mxfp8_glu import saved_situ
from rtx.experimental_situ_eden import situ_eden
from rtx.experimental_situ_moe import SHARED_SCHEDULE
from rtx.fp8 import mxfp8_linear


def plans(mode, role):
    if role == "shared":
        if mode == "mx":
            return ("128x64", "64x64", "128x128")
        j = {"adjoint_path": "paired_wide", "pack_scales": True, "joint_dy": True}
        return [
            {},
            j,
            j | {"joint_tile": "64x64x256"},
            j | {"joint_tile": "64x32x128", "down_dw_tile": "64x128"},
            j
            | {
                "joint_tile": "64x64x128",
                "gu_dw_tile": "64x128",
                "down_dw_tile": "64x128",
            },
            j
            | {
                "joint_tile": "64x64x256",
                "down_dw_tile": "64x64",
                "gu_dw_tile": "64x128",
            },
            j
            | {
                "joint_tile": "64x64x256",
                "down_dw_tile": "64x128",
                "gate_path": "pingpong",
            },
        ]
    if mode == "mx":
        return [
            {"idx": i, "f": f, "dx": dx, "dw": dw, "stream": s}
            for i, f, dx, dw, s in (
                (1, "n2", "n2", "n2", "dual_stream"),
                (1, "n2", "n2", "n2", "single"),
                (1, "m2", "m2", "n2", "dual_stream"),
                (1, "n4", "n4", "m2", "dual_stream"),
                (1, "n1", "n1", "n1", "single"),
                (0, "n2", "n2", "n2", "dual_stream"),
                (2, "n2", "n2", "n2", "dual_stream"),
            )
        ]
    return [
        ("k256", "k256", "64x128", "serial"),
        ("k256_full_n", "k256", "64x128", "serial"),
        ("k256", "plain", "64x128", "dw_first"),
        ("projection_wide", "k256", "64x64", "dx_first"),
        ("plain", "plain", "64x128", "serial"),
        ("plain", "k256", "plain", "dw_first"),
        ("k256_full_n", "plain", "64x64", "dx_first"),
    ]


def operator(mode, role, p, args):
    if role == "shared":
        if mode == "mx":

            def f(*args):
                return saved_situ(*args, gate_tile=p)
        else:
            plan = replace(SHARED_SCHEDULE, **p)

            def f(*args):
                return situ_eden(*args, schedule=plan, rotation_size=16)
    elif mode == "mx":
        cf, cb = tt.mx_linear(p, args[0].shape[0], *args[1].shape)

        def f(*args):
            return mxfp8_linear(
                *args, autotune=False, dynamic_config=cf, backward_config=cb
            )
    else:
        fw, dx, dw, o = p

        def f(*args):
            return direct_projection(*args, fwd=fw, dx=dx, dw=dw, parallel=o)

    return f


def build(mode, role, p, args, dy):
    f = operator(mode, role, p, args)

    def call():
        y = f(*args)
        return (y.detach(), *torch.autograd.grad(y, args, dy))

    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = call()
    return graph, out


def inputs(m, d, role, seed):
    torch.manual_seed(seed)

    def rand(n, k, scale):
        return (torch.randn(n, k, device="cuda") * scale).bfloat16().requires_grad_()

    n = d * 3 if role == "qkv" else d
    x = rand(m, d, 1 if role != "out" else 0.2)
    dy = rand(m, n, 0.02).detach()
    args = (
        (x, rand(1024, d, 0.02), rand(d, 512, 0.007))
        if role == "shared"
        else (x, rand(n, d, 0.02))
    )
    return args, dy


def run(m, d, mode, role):
    args, dy = inputs(m, d, role, 8113)
    candidates = plans(mode, role)
    arms = []
    records = []
    for p in candidates:
        arm = build(mode, role, p, args, dy)
        v = replay(arm, 22)
        if not arms:
            ref = v
        err = errors(ref, v)
        print(role, mode, p, "err", max(err), flush=True)
        records.append({"p": p, "err": err, "ms": []})
        arms.append(arm)
    for i in range(10):
        for idx, t in timed(arms, list(range(len(arms)))[:: 1 - 2 * (i % 2)], 16):
            records[idx]["ms"].append(t)
    print(
        mode,
        role,
        [(round(1000 * median(r["ms"]), 1), round(max(r["err"]), 5)) for r in records],
        flush=True,
    )
    return records


def directions(e, m, d, role, chosen, *, mx_first=None):
    from . import compare_situ_mx as pair

    args, dy = inputs(m, d, role, 8114)
    if role == "shared":
        ref = pair.oracle(args, None, None, dy)
    else:
        x, w = args
        out = x.float() @ w.float().T
        ref = (out.detach(), *torch.autograd.grad(out, args, dy))
    if mx_first is None:
        mx_first = e == 128
    labels = ("mx", "nv") if mx_first else ("nv", "mx")
    arms, checks = {}, {}
    for mode in labels:
        torch.compiler.reset()
        torch.manual_seed(321)
        fn = operator(mode, role, chosen[role + mode], args)
        arms[mode] = pair.capture(fn, args, dy)
        torch.manual_seed(321)
        checks[mode] = pair.screen(arms[mode], ref)[1]
    result = pair.measure(arms, labels, 12)
    groups, speed = pair.speed(result["groups"])
    worst = list(map(min, zip(*groups, strict=True)))
    print(role, speed, worst, flush=True)
    return {"checks": checks, "speed": speed, "worst": worst, **result}


if __name__ == "__main__":
    from .report_situ_h128_front import select

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experts", type=int, choices=(64, 128))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--measure", type=Path, help="Measure phases using this saved screen"
    )
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Use a fresh output")
    settings()
    e = a.experts
    m, d = (8192, 768) if e == 128 else (4096, 1024)
    r = {}
    if a.measure:
        chosen = select(json.loads(a.measure.read_text()))
        r.update(
            selected=chosen,
            experts=e,
            tokens=m,
            width=d,
            torch=str(torch.__version__),
            device=str(torch.cuda.get_device_properties(0).uuid),
        )
    with torch.cuda.stream(torch.cuda.Stream()):
        for role in ("shared", "qkv", "out"):
            if a.measure:
                r[role] = directions(e, m, d, role, chosen)
            else:
                for mode in ("nv", "mx"):
                    r[role + mode] = run(m, d, mode, role)
    with a.output.open("x") as f:
        json.dump(r, f, allow_nan=False)
        f.write("\n")
