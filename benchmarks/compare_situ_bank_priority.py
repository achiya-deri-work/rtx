"""Isolate the cost of L2 retention through an entire E128 expert update."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from cutlass import Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels import nvfp4_gemm, situ_square_weights
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_square_weights import StreamingSquareWeights

from . import probe_situ_published_grid as grid

KEEP = (
    "{ .reg .b64 policy; createpolicy.fractional.L2::evict_last.b64 policy, 1.0; "
    "st.global.L2::cache_hint.u32 [{$r0}], {$r1}, policy; }"
)


class KeepForward(StreamingSquareWeights):
    forward_store = forward_scale_store = KEEP


class KeepTranspose(StreamingSquareWeights):
    backward_store = KEEP


@dataclass(frozen=True)
class Release:
    """Return one aligned, consumed payload to ordinary L2 replacement priority."""

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x).launch(grid=(m // 32768, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x):
        line = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        nvvm.inline_ptx_hl(
            "applypriority.global.L2::evict_normal [{$r0}], 128;",
            read_only_args=[x.iterator + line * 128],
        )


def candidate(mode, plans, work, ref, optimizer):
    original = nvfp4_gemm.compile_nvfp4_grouped_gemm
    observed = set()

    def weights(*args):
        gate = args[2]
        observed.add("gate" if gate else "down")
        cls = KeepForward
        if gate and mode != "forward":
            cls = StreamingSquareWeights if mode == "down" else KeepTranspose
        return cls(*args)

    def compile_gemm(*args, **kwargs):
        fn = original(*args, **kwargs)
        if mode != "release":
            return fn
        dx = kwargs.get("outer_factor_mode") == "expert_row"
        down = kwargs.get("wide_panel") and kwargs.get("outer_factor_mode") == "pair"
        if not (dx or down):
            return fn

        def consume(*operands):
            fn(*operands)
            bank = operands[1].view(torch.uint8)
            assert bank.is_contiguous() and bank.data_ptr() % 128 == 0
            assert bank.numel() == (12 if dx else 3) * 1024**2
            observed.add("dx_release" if dx else "down_release")
            launch(Release(), bank.numel(), 1, bank, bank)

        return consume

    with (
        patch.object(situ_square_weights, "StreamingSquareWeights", weights),
        patch.object(nvfp4_gemm, "compile_nvfp4_grouped_gemm", compile_gemm),
    ):
        run = grid.build(mode, plans, work, ref, optimizer, "registered")
    expected = {"gate", "down"}
    if mode == "release":
        expected.update(("dx_release", "down_release"))
    assert observed == expected, observed
    return run


def compare(opt, modes, pair, reverse, pressure=False):
    shape, base, mx = grid.registered(3)
    assert tuple(shape) == (128, 256, 4, 768, 128)
    nv = replace(
        base, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
    )
    assert nv.dx_panel == 0 and nv.down_panel == 384
    plans = {"nv": nv, "mx": mx}
    work = grid.pub.inputs(shape)
    initial = work[0][1:3]
    ref = grid.pub.oracle(*work)
    runs = {}
    for name in ["nv", *modes, "mx"][:: -1 if reverse else 1]:
        print(name, flush=True)
        if name in modes:
            runs[name] = candidate(name, plans, work, ref, opt)
        else:
            order = "registered" if name == "nv" else None
            runs[name] = grid.build(name, plans, work, ref, opt, order)
    # This check changes the input and dispatch. All FP32 comparisons have
    # to run first against the untouched sample.
    for name in modes:
        for k in ("nv", name):
            runs[k].opt.restore(initial)
        grid.pub.check({"nv": runs["nv"], "publish": runs[name]}, work)
    for runner in runs.values():
        runner.opt.restore(initial)
    times = {name: [] for name in runs}
    for i in range(22):
        for name in list(runs)[:: (-1) ** i]:
            torch.manual_seed(990 + i)
            row = grid.pub.clock(runs[name], 6)
            if i >= 6:
                times[name].append(row)
    for name, samples in times.items():
        print(
            name,
            [round(median(v) * 1000, 2) for v in zip(*samples, strict=True)],
            flush=True,
        )
    result = {
        "optimizer": opt,
        "shape": shape,
        "nv": asdict(nv),
        "mx": mx.to_dict(),
        "reverse": reverse,
        "device": torch.cuda.get_device_properties(0).name,
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__,
        "screen_ms": times,
        "capture_bytes": {k: r.peak for k, r in runs.items()},
        "checks": {k: r.checks for k, r in runs.items()},
    }
    if pair:
        result["candidate"] = pair
        traffic = None
        if pressure:
            traffic = torch.zeros(64 * 1024**2, device="cuda", dtype=torch.float32)
            result["intervening_bytes"] = traffic.nbytes
        for k in ("mx", "nv") if reverse else ("nv", "mx"):
            result[k + "_pair"] = grid.pub.measure(
                {k: runs[k], "publish": runs[pair]}, k, initial, 6, traffic
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("optimizer", choices=["adamw", "muon"])
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--pressure",
        action="store_true",
        help="Sweep 256 MiB before each paired update outside the timers.",
    )
    modes = ["forward", "down", "split", "release"]
    p.add_argument("--pair", choices=modes)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        result = compare(a.optimizer, modes, a.pair, a.reverse, a.pressure)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
