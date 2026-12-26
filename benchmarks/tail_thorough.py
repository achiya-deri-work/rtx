"""Scoped configuration space for the fullgraph prenorm experiments on SM120."""

from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from itertools import product
from random import Random
from unittest.mock import patch

import torch
from cutlass import Int32, cute

from rtx.kernels import mxfp8_saved as saved

from . import tail_fast_layers as layers
from . import tail_fast_rope as rope
from . import tail_prenorm as pre
from . import tail_prenorm_dw as dw
from . import tail_situ_norm as situ

ROLES = ("qkv", "out", "situ")
# Changes affect movement, tile residency and ordering only.
RASTERS = ("n2", "m2", "n1", "n4", "m4")
CAPS = (0, 64, 96, 128)
ROWS = (1, 2, 4, 8, 16)


def base(ref, mode, role):
    if role == "rope":
        return {"forward": 1, "backward": 8}
    p = ref["models"][mode]["plans"][role]
    old = p["specs"][p["index"]]
    if role == "situ":
        if mode == "nv":
            plan = p["plan"]
            return {
                key: plan[key]
                for key in (
                    "joint_tile",
                    "down_k128",
                    "dx_k128",
                    "dw_k128",
                    "gu_dw_tile",
                    "down_dw_tile",
                    "adjoint_path",
                )
            } | {"gate": "tma", "fcap": 0, "bcap": 0}
        return {"tile": old, "down": "n2", "dx": "n2", "dw": "n2", "fcap": 0, "bcap": 0}
    if mode == "nv":
        spec = dict(zip(("f", "dx", "dw", "order"), old, strict=True))
    else:
        spec = {"idx": old, "f": "n2", "dx": "n2", "dw": "n2", "stream": "dual_stream"}
    return spec | ({"fcap": 0, "bcap": 0} if role == "qkv" else {})


def space(anchor, mode, role):
    if role == "rope":
        return [{"forward": a, "backward": b} for a, b in product(ROWS, repeat=2)]
    if mode == "nv" and role == "situ":
        options = {
            "gate": ("tma", "pingpong", "register"),
            "joint_tile": ("64x32x128", "64x64x128", "64x64x256", ""),
            "down_dw_tile": ("64x128", "64x64", ""),
            "gu_dw_tile": ("", "64x128", "64x64"),
            "adjoint_path": ("paired_join", "paired_wide"),
            "dx_k128": (False, True),
            "down_k128": (False, True),
            "dw_k128": (False, True),
        }
    elif mode == "nv":
        options = {
            "f": ("plain", "k256", "projection_wide"),
            "dx": ("plain", "k256"),
            "dw": ("64x64", "64x128", "plain", "k256"),
            "order": ("dx_first", "dw_first") + (("serial",) if role == "out" else ()),
        }
    elif role == "situ":
        options = {
            "tile": ("128x64", "128x128", "64x64"),
            "down": RASTERS,
            "dx": RASTERS,
            "dw": RASTERS,
        }
    else:
        options = {
            "f": RASTERS,
            "dx": RASTERS,
            "dw": RASTERS,
            "stream": ("dual_stream", "single"),
        }
        if role == "out":
            options["idx"] = (1, 0, 2)
    if role != "out":
        options.update(fcap=CAPS, bcap=CAPS)
    return options


def propose(anchor, mode, role, count, seen=(), parents=()):
    if role == "rope":
        return [anchor] + [a for a in space(anchor, mode, role) if a != anchor]
    opts = space(anchor, mode, role)
    rng = Random(2441 + len(seen))
    batch = []

    def add(p):
        if p.get("dw_k128") and p.get("down_dw_tile") and p.get("gu_dw_tile"):
            return
        if p not in seen and p not in batch:
            batch.append(p)

    if not parents:
        add(anchor)
        # Visit every single-axis move before mixing the more promising axes.
        for name, vs in opts.items():
            for val in vs:
                add(anchor | {name: val})
        if mode == "mx":
            for value in RASTERS[1:]:
                add(anchor | {"dx": value, "dw": value})
    keys = list(opts)
    for _ in range(2048):
        if len(batch) >= count:
            break
        parent = rng.choice(parents or [anchor])
        moves = rng.sample(
            keys, rng.choice((1, 2, 2, 3)) if parents else rng.choice((2, 3))
        )
        add(parent | {a: rng.choice(opts[a]) for a in moves})
    return batch[:count]


def raster(gemm, name):
    return replace(gemm, raster=name[0], grid_swizzle=int(name[1]))


def gradient(cfg, p):
    return replace(
        cfg,
        dx=replace(cfg.dx, gemm=raster(cfg.dx.gemm, p["dx"])),
        dw=replace(cfg.dw, gemm=raster(cfg.dw.gemm, p["dw"])),
    )


def mx_linear(p, m, n, k):
    f, b = layers.shared_schedules(p["idx"], m, n, k)
    if "forward_idx" in p:
        f, _ = layers.shared_schedules(p["forward_idx"], m, n, k)
    f = replace(f, gemm=raster(f.gemm, p["f"]))
    b = replace(gradient(b, p), stream_schedule=p["stream"])
    prob = pre.fp8.MXFP8Problem(m, n, k)
    if reason := f.rejection(prob) or b.implementation_rejection(prob):
        raise ValueError(reason)
    return f, b


def spec(p, mode, role):
    if mode == "mx":
        return p["tile"] if role == "situ" else p["idx"]
    if role == "situ":
        return p["joint_tile"]
    return tuple(p[key] for key in ("f", "dx", "dw", "order"))


def nv_plan(p, original):
    return replace(
        original,
        **{
            key: value
            for key, value in p.items()
            if key not in ("gate", "fcap", "bcap")
        },
    )


@lru_cache(maxsize=96)
def _compile(op, types, device, cap):
    tensors = tuple(
        cute.runtime.make_fake_tensor(
            t, (cute.sym_int(),), stride=(1,), assumed_align=t.width // 8
        )
        for t in types
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        op,
        tensors[0],
        tensors[1:],
        Int32(1),
        Int32(1),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --ptxas-options '-O3 --maxrregcount={cap}'",
    )


def launcher(cap):
    def launch(op, m, n, *args):
        limit = cap(op)
        if not limit:
            return saved.launch(op, m, n, *args)
        args = tuple(
            (x.view(torch.uint8) if x.element_size() == 1 else x).view(-1) for x in args
        )
        with torch.cuda.device(args[0].device):
            fn = _compile(
                op,
                tuple(saved._TYPES[x.dtype] for x in args),
                args[0].device.index,
                limit,
            )
            fn(args[0], args[1:], m, n)

    return launch


def mx_key(p):
    @lru_cache(maxsize=16)
    def key(m, k, h, o, gate_tile="base"):
        cfg = situ.mx._policy(m, k, h, o, gate_tile)
        cfg = replace(
            cfg,
            down_gemm=raster(cfg.down_gemm, p["down"]),
            gate_backward=gradient(cfg.gate_backward, p),
            down_backward=gradient(cfg.down_backward, p),
        )
        return situ.mx._config_key(cfg)

    return key


@contextmanager
def dispatch(plans):
    """Single-process, single-recipe scope from warmup through final replay."""
    mq = plans.get("mx", {}).get("qkv")
    sq = plans.get("mx", {}).get("situ")
    sn = plans.get("nv", {}).get("situ")
    rf = plans.get("rope", {}).get("forward", 1)
    old_mm = situ.nv._mm

    def qf(op):
        return plans.get(op.mode, {}).get("qkv", {}).get("fcap", 0)

    def qb(op):
        mode = "mx" if isinstance(op, dw.MXColumns) else "nv"
        return plans.get(mode, {}).get("qkv", {}).get("bcap", 0)

    def sc(op):
        if isinstance(op, situ.MXGateAxes):
            return (sq or {}).get("bcap", 0)
        return ((sq if isinstance(op, situ.MXNorm) else sn) or {}).get("fcap", 0)

    def mm(a, b, warps, mode="plain", *args, **kwargs):
        if mode == "gate_tma_row" and sn:
            mode = "gate_" + sn["gate"] + "_row"
        return old_mm(a, b, warps, mode, *args, **kwargs)

    def forward(op, m, n, *args):
        if not op.backward:
            op = replace(op, rows=rf)
        return saved.launch(op, m, n, *args)

    def qkv_schedules(idx, m, n, k):
        return mx_linear(mq, m, n, k)

    with (
        patch.object(pre, "launch", launcher(qf)),
        patch.object(dw, "launch", launcher(qb)),
        patch.object(situ, "launch", launcher(sc)),
        patch.object(rope, "launch", forward),
        patch.object(
            pre, "shared_schedules", qkv_schedules if mq else pre.shared_schedules
        ),
        patch.object(situ.nv, "_mm", mm if sn else old_mm),
        patch.object(situ.mx, "_key", mx_key(sq) if sq else situ.mx._key),
    ):
        yield
