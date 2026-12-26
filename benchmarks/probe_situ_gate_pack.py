"""Evaluate independent down-bank packing alongside the H128 gate/up GEMM."""

import argparse
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from statistics import median

import torch
from cutlass import BFloat16, Float4E2M1FN, Float32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx import experimental_situ_moe as moe
from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _product_fake
from rtx.fp4 import _packed_fp4_view
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.nvfp4_gemm import _fake_nvfp4_scales
from rtx.kernels.situ_eden import (
    FmaGate,
    Fused,
    NVFP4Problem,
    RegisterGate,
    compile_fused,
    schedule,
)
from rtx.kernels.situ_eden_peaks import Peaks
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_overlap import GatePrefix
from rtx.kernels.situ_square_weights import SquareWeights, StreamingSquareWeights

from .probe_situ_pair_peak import case, inputs


class MixedPack(SquareWeights):
    @cute.jit
    def pack_sync(self):
        # Only the first sixteen complete warps enter the pack branch.
        # A non-aligned named barrier allows the 17th warp to exit.
        nvvm.inline_ptx_hl(
            "barrier.sync 1, 512;", write_only_types=[], read_only_args=[]
        )


class MixedStream(MixedPack):
    stream_input = True


class MixedGrid:
    @cute.kernel
    def kernel(
        self,
        qx,
        qw,
        sx,
        sw,
        out,
        aux,
        tma_x,
        tma_x_tensor,
        tma_w,
        tma_w_tensor,
        tma_sx,
        tma_sx_tensor,
        tma_sw,
        tma_sw_tensor,
        tma_out,
        tma_out_tensor,
        tiled_mma,
        a_layout,
        b_layout,
        sfa_layout,
        sfb_layout,
        scale_a_flat_layout,
        scale_b_flat_layout,
        out_layout,
        active_capacity,
    ):
        b, _, expert = cute.arch.block_idx()
        if b < self.compute_blocks:
            self._kernel_body(
                qx,
                qw,
                sx,
                sw,
                out,
                aux[0],
                tma_x,
                tma_x_tensor,
                tma_w,
                tma_w_tensor,
                tma_sx,
                tma_sx_tensor,
                tma_sw,
                tma_sw_tensor,
                tma_out,
                tma_out_tensor,
                tiled_mma,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                scale_a_flat_layout,
                scale_b_flat_layout,
                out_layout,
                self.m_tiles,
                self.num_k_tiles,
            )
        else:
            # Independent CTAs. No TMA reads from these stores until the
            # following down projection, which depends on the entire grid.
            if cute.arch.thread_idx()[0] < 512:
                idx = expert * self.bank_tiles + b - self.compute_blocks
                self.bank.pack_block(aux[1], aux[2], idx)


class MixedTma(MixedGrid, Fused):
    pass


class MixedFma(MixedGrid, FmaGate):
    pass


class MixedRegister(MixedGrid, RegisterGate):
    pass


@lru_cache(maxsize=32)
def compile_mixed(e, c, d, panel, gate, streaming):
    assert d % 256 == 0 and c % 128 == 0 and e > 1
    cfg = schedule("gate_" + gate + "_row", 16)
    kernel = {"tma": MixedTma, "fma": MixedFma, "register": MixedRegister}[gate](
        NVFP4Problem(c, 256, d),
        cfg,
        "gate_register_row" if gate == "register" else "gate_tma_row",
        False,
    )
    assert (
        cfg.num_threads == 544
        and kernel.work_tiles_per_cta == 1
        and not cfg.persistent_waves
    )
    kernel.batch_count = e
    kernel.batch_output_shape = (c, 256)
    kernel.rotation_size = 128
    kernel.reuse_gate = False
    kernel.save_pre = True
    kernel.compute_blocks = kernel.grid_ctas
    kernel.bank_tiles = d // 32
    kernel.grid_ctas += kernel.bank_tiles
    kernel.bank = (MixedStream if streaming else MixedPack)(d, 128, False, True, panel)

    def matrix(t, m, k):
        return cute.runtime.make_fake_tensor(t, (m, k), stride=(k, 1), assumed_align=16)

    def vec(t, n):
        return cute.runtime.make_fake_tensor(t, (n,), stride=(1,), assumed_align=4)

    m = e * c
    elems = e * d * 128
    aux = (vec(Float32, 2), vec(Float32, m), vec(Uint8, m * 64), vec(Uint8, m * 8))
    pack = (vec(Float32, 1), *(vec(Uint8, elems // width) for width in (2, 16, 2, 16)))
    return cute.compile(
        kernel,
        matrix(Float4E2M1FN, m, d),
        matrix(Float4E2M1FN, e * 256, d),
        _fake_nvfp4_scales(m, d, cfg),
        _fake_nvfp4_scales(e * 256, d, cfg),
        matrix(BFloat16, m, 256),
        (aux, vec(BFloat16, elems), pack),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


def flat(t):
    return (t.view(torch.uint8) if t.element_size() == 1 else t).view(-1)


def run(x, g, w, inv, plan, mode):
    n, d = x.shape
    e = g.shape[0]
    m = inv.numel()
    c = m // e
    dx, panel = plan.dx_panel, plan.down_panel
    assert n % 128 == 0 and d % 256 == 0 and c % 128 == 0 and m == e * c
    assert g.shape == (e, 256, d) and w.shape == (e, d, 128)
    assert all(
        t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0
        for t in (x, g, w)
    )
    assert inv.dtype == torch.int64 and inv.is_contiguous() and inv.shape[0] == n
    streaming = plan.overlap_scan.endswith("_stream")
    ctor = StreamingSquareWeights if streaming else SquareWeights
    key = "gate_" + plan.gate + "_row"
    op = GatePrefix(
        ctor(256, d, True, True, dx),
        ctor(d, 128, False, True, panel),
        Peaks(d, 128, e * d, 0.5, True, True, e),
        n,
        True,
        True,
        2048,
    )
    params = (x, g, w, dx, panel, True, True, 2048, True, False, True, streaming, inv)
    if mode == "base":
        outputs = moe._overlap_square(*params)
    else:
        outputs = moe._overlap_square_fake(*params)
    r, f, gq, sg, gt, st, wq, sw, wt, swt, aq, sa, eq, index = outputs
    z = _product_fake(aq, gq, sa, sg, f[:2], [eq], key, 16, experts=e)
    if mode != "base":
        p = f.new_empty(op.first_count)
        launch(
            op, n, d, x, g, w, r, f, p, f[1:2], gq, sg, gt, st, f[3:], wq, sw, wt, swt
        )
    mats = (
        _packed_fp4_view(aq),
        _packed_fp4_view(gq),
        sa.view(m // 128, d // 128, 1024),
        sg.view(e * 2, d // 128, 1024),
        z[0],
    )
    aux = (f[:2], eq, flat(z[1]), flat(z[2]))
    down_args = (w, f[3:], wq, sw, wt, swt)

    def pack():
        launch(op.down, e * d, 128, *down_args)

    def scatter():
        launch(WarpScatter(d, inv.shape[1]), n, d, x, f, r, inv, aq, sa, eq, index)

    def gate():
        compile_fused(c, 256, d, key, 16, e)(*mats, aux)

    def path():
        scatter()
        gate()

    if mode == "mixed":
        scatter()
        compile_mixed(e, c, d, panel, plan.gate, streaming)(
            *mats, (aux, flat(w), tuple(flat(t) for t in down_args[1:]))
        )
    elif mode == "base":
        gate()
    elif mode == "serial":
        pack()
        path()
    elif mode.startswith("early"):
        _launch_paired(
            path, pack, down_args, x.device, caller_first=mode.endswith("gate")
        )
    elif mode.startswith("late"):
        scatter()
        _launch_paired(
            gate, pack, down_args, x.device, caller_first=mode.endswith("gate")
        )
    else:
        raise ValueError(mode)
    return [*outputs, *z]


@torch.no_grad()
def check(idx, reverse):
    shape, plan, _ = case(idx)
    if idx == 5:
        plan = replace(plan, overlap_scan="gate_stream")
    (x, g, w, _), _, inv, _ = inputs(shape)
    keys = [
        "base",
        "serial",
        "early_pack",
        "early_gate",
        "late_pack",
        "late_gate",
        "mixed",
    ]
    graphs = {}
    for key in keys[::-1] if reverse else keys:
        run(x, g, w, inv, plan, key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = run(x, g, w, inv, plan, key)
        graphs[key] = graph, outputs
    for i, std in enumerate((0.02, 1e-23, 0.0, 0.018)):
        x.normal_()
        for t in (g, w):
            t.normal_(std=std)
        inv.copy_(torch.randperm(inv.numel(), device="cuda").view_as(inv))
        for key in keys:
            graph, out = graphs[key]
            for t in out:
                flat(t).view(torch.uint8).fill_(165 if key == "base" else 90)
            graph.replay()
            for j, (a, b) in enumerate(zip(out, graphs["base"][1], strict=True)):
                if not torch.equal(
                    flat(a).view(torch.uint8), flat(b).view(torch.uint8)
                ):
                    raise AssertionError((idx, i, key, j))
    sweep = torch.empty(64 * 1024**2, device="cuda")
    times = {}
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for reps in (16, 1):
        samples = {key: [] for key in keys}
        for i in range(28):
            for key in reversed(graphs) if i % 2 else graphs:
                graph = graphs[key][0]
                if reps == 1:
                    sweep.fill_(0.25 + i)
                else:
                    graph.replay()
                a.record()
                for _ in range(reps):
                    graph.replay()
                b.record()
                b.synchronize()
                if i >= 4:
                    samples[key].append(a.elapsed_time(b) * 1000 / reps)
        print(
            idx, reps, {k: round(median(v), 3) for k, v in samples.items()}, flush=True
        )
        times["warm" if reps > 1 else "sweep"] = samples
    return {
        "shape": shape,
        "gate": plan.gate,
        "streaming": plan.overlap_scan.endswith("_stream"),
        "us": times,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    doc = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": args.reverse,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in [3, 6, 5, 0, 1]:
            doc["rows"].append(check(idx, args.reverse))
            args.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
