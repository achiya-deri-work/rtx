"""Matched masked D512 training. Change gate/up grid and output gain only."""

import argparse
import gc
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from cutlass import Float32, Int32, cute
from torch import Tensor
from torch.utils.cpp_extension import load

from rtx.kernels.situ_eden_peaks import Peaks, _block_max

from . import dense_gate_grid as src
from . import masked_partner_source as parent

split = parent.split
train = parent.train
eden = src.eden
MODES = ("nn", "gain", "near", "near_gain", "near_pre", "near_value", "upper")
# Frozen from the projection coefficients on the first seed.
GAIN = {"native": 1.006, "near": 1.012}


@dataclass(frozen=True)
class GatePeaks(Peaks):
    gain: float = 1.0

    @cute.kernel
    def finish(self, partial, factors, m: Int32, weight_factors):
        # Keep all original factors for packing and backward. Two adjacent
        # scalars at the end of the allocation are consumed only by gate.
        idx = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lo, hi = Int32(0), m
        if idx == 1:
            lo, hi = m, m + self.gate_chunks
        if idx == 2:
            lo, hi = m + self.gate_chunks, m + self.weight_chunks
        result = _block_max(partial, lo, hi)
        if tid == 0:
            peak = cute.arch.fmax(result.bitcast(Float32), Float32(1e-20), nan=True)
            outer = peak * Float32(1 / 1536)
            if idx == 2:
                factors[2] = Float32(1 / 16)
                factors[3] = outer
            else:
                factors[idx] = outer
                if idx == 0:
                    outer *= Float32(self.gain)
                factors[4 + idx] = outer


@torch.library.custom_op("rtx_study::gate_peaks", mutates_args=(), device_types="cuda")
def peaks(
    x: Tensor, g: Tensor, w: Tensor, compiled: bool, grid: str
) -> tuple[Tensor, Tensor, Tensor]:
    eden._check_sm12x(x.device)
    m, k = x.shape
    o, h = w.shape
    eden._aligned(m, k)
    eden._aligned(o, h)
    eden._aligned(2 * h, k)
    if (o, h, k) != (512, 1280, 512) or grid not in GAIN:
        raise ValueError("Expected calibrated gate/up shape and grid")
    eden._check_buffers(
        x.device,
        [x, g, w],
        [
            ((m, k), torch.bfloat16),
            ((2 * h, k), torch.bfloat16),
            ((o, h), torch.bfloat16),
        ],
    )
    r, ones, factors = _fake(x, g, w, compiled, grid)
    op = GatePeaks(
        k,
        h,
        o,
        0.5,
        compiled,
        all(z.data_ptr() % 16 == 0 for z in (x, g, w)),
        gain=GAIN[grid],
    )
    partial = r.new_empty(m + op.weight_chunks)
    src.base.launch(op, m, k, x, g, w, r, ones, partial, factors)
    return r, ones, factors


@peaks.register_fake
def _fake(x, g, w, compiled, grid):
    return tuple(
        x.new_empty(n, dtype=torch.float32)
        for n in (x.shape[0], g.shape[0] + w.shape[0], 6)
    )


class _Gain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan, grid):
        r, ones, f = peaks(x, g, w, torch.compiler.is_compiling(), grid)
        rg, rd = ones.split((g.shape[0], w.shape[0]))
        fx, fg, fz, fd = f[:4].split(1)
        a = (*src.pack(x, fx, r, False, grid), fx)
        b = (*src.pack(g, fg, rg, True, grid), fg)
        down = (*eden._prepare(w, [fd, rd], "linear_down_row"), fd)
        pre, q, s = eden._mm(a, b, plan.gate_warps, "gate_tma_row", r, factors=f[4:])
        z = (q, s, fz)
        out = eden._mm(z, down, plan.gate_warps, k128=plan.down_k128, factors=f[2:4])[0]
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.plan, ctx.dx_panel, ctx.experts, ctx.joint_peaks = plan, 0, 1, True
        ctx.save_for_backward(r, pre, *a, *b, *down, *z)
        return out

    backward = staticmethod(eden._SiTU.backward)


class _Cross(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, plan, pre_only):
        first, second = src.base._Capture(), src.base._Capture()
        out = eden._SiTU.forward(first, x, g, w, 0.5, plan, False, None)
        alt = src._GridSiTU.forward(second, x, g, w, plan, "near", "near")
        r, pre, *packed = first.saved
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.plan, ctx.dx_panel, ctx.experts, ctx.joint_peaks = plan, 0, 1, True
        ctx.save_for_backward(r, second.saved[1] if pre_only else pre, *packed)
        return out if pre_only else alt

    backward = staticmethod(eden._SiTU.backward)


def situ(x, g, w, schedule, mode):
    if mode == "control":
        return eden.situ_eden(x, g, w, schedule=schedule, rotation_size=16)
    if mode in ("nn", "near", "upper"):
        grid = "native" if mode == "nn" else mode
        return src.situ(x, g, w, schedule, grid, grid)
    assert (
        mode in MODES
        and schedule.linear_pack
        and schedule.joint_peaks
        and schedule.gate_path == "tma"
    )
    flat, plan = eden._arguments(x, g, w, 0.5, 16, False, schedule)
    plan = eden._DenseRotationPlan(
        **{key: getattr(plan, key) for key in eden._DENSE_FIELDS}
    )
    if mode in ("near_pre", "near_value"):
        return _Cross.apply(flat, g, w, plan, mode == "near_pre").view_as(x)
    return _Gain.apply(
        flat, g, w, plan, "native" if mode == "gain" else "near"
    ).view_as(x)


class Dense(train.Dense):
    def forward(self, x):
        return situ(
            x, self.gate_up_proj.weight, self.down_proj.weight, self.plan, self.mode
        )


def build(a, key):
    model = train.build(a, key)
    for layer in model.layers:
        layer.mlp = Dense(layer.mlp, False, a.plans["situ"])
        layer.mlp.mode = a.grad
    return model


def hashes():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                src.__file__,
                src.base.__file__,
                parent.__file__,
                split.__file__,
            ),
        )
    }


def trial(a, ids, extra, window, mx, runs):
    if a.grad in ("nn", "near_pre"):
        record = parent._trial(a, ids, extra, window, mx, runs)
    else:
        ref = runs["nn"][1]
        arm = train.DecoderArm(a, "publish", ids, model_factory=build)
        assert arm.init == ref["init"] and split.phase.tail.names(
            arm
        ) == split.phase.tail.names(mx)

        # Interventions changing the projection must be permitted to change
        # the first forward loss. Verify identity independently via init/RNG.
        def score(data):
            native = arm.check(data)
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            common = train.common_readout(mx, arm, data, {"mx": mx.check(data)})[
                "publish"
            ]
            assert native == arm.check(data)
            return {"native": native, "common": common}

        checks = []
        for step in split.audit.STEPS:
            if step > arm.cursor:
                arm.advance(step - arm.cursor)
            assert arm.cursor == step
            checks.append({"step": step, **score(ids[a.steps :])})
            if len(checks) % 4 == 1:
                print(a.opt, a.seed, a.grad, step, checks[-1]["native"], flush=True)
        train.verify(arm, a.opt)
        assert arm.cursor == 1500 and torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        rng = sha256(arm.rng.numpy()).hexdigest()
        assert rng == ref["rng"]["B"]
        record = {
            k: ref[k]
            for k in (
                "opt",
                "seed",
                "init",
                "archive",
                "data",
                "validation",
                "device",
                "torch",
            )
        }
        record.update(
            grad=a.grad,
            rng=rng,
            extra=window,
            records=checks,
            history=arm.history,
            additional=score(extra),
            source=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
    record["study"] = hashes()
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=128),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(split, "GRADS", args.modes),
        patch.object(split, "build", build),
        patch.object(split, "trial", trial),
    ):
        for seed in args.seeds:
            split.run(args.opt, seed, args.out)
            gc.collect()
