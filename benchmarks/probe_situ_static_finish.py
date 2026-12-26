"""Specialize the two peak reductions and screen exact gate unrolls."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_moe import SiTUExpertSchedule, _overlap_square
from rtx.kernels import situ_overlap
from rtx.kernels.situ_eden_peaks import _warp_max

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_publish import gate_schedule
from .compare_situ_step import dynamic
from .probe_situ_bank_table import screen as byte_screen
from .probe_situ_bank_table import whichtest


@dataclass(frozen=True)
class Static(situ_overlap.Overlap):
    atomic = False

    @cute.jit
    def reduce(self, p, offset: cutlass.Constexpr, size: cutlass.Constexpr):
        tid = cute.arch.thread_idx()[0]
        bits = Int32(0)
        for j in cutlass.range_constexpr((size + 1023) // 1024):
            at = j * 1024 + 4 * tid
            if at < size:
                words = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Int32] * 4,
                    read_only_args=[p.iterator + offset + at],
                )
                for i in cutlass.range_constexpr(4):
                    bits = cutlass.max(bits, words[i] & 0x7FFFFFFF)
        return bits

    @cute.kernel
    def finish(self, p, f, first: cutlass.Constexpr):
        tid = cute.arch.thread_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(8)
        )
        dst = Int32(1 if self.first_gate == first else 3)
        start = self.tokens + (0 if first else self.first_count)
        size = self.first_count if first else self.second_count
        bits = Int32(0)
        if cute.arch.block_idx()[0] == 1:
            bits = self.reduce(p, 0, self.tokens)
            dst = Int32(0)
        else:
            bits = self.reduce(p, start, size)
        bits = _warp_max(bits)
        if tid % 32 == 0:
            scratch[tid // 32] = bits
        cute.arch.sync_threads()
        bits = _warp_max(scratch[tid % 8])
        if tid == 0:
            f[dst] = cute.arch.fmax(
                bits.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            if cutlass.const_expr(self.atomic):
                f[0] = Float32(0)
                f[2] = Float32(1 / 16)
                other = 3 if self.first_gate else 1
                f[other] = Float32(0)
            if dst == 0:
                f[2] = Float32(1 / 16)


@dataclass(frozen=True)
class Atomic(Static):
    atomic = True
    cta = True

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        if cutlass.const_expr(
            not self.late_x
            or not self.peaks.compiled
            or self.tokens % 16 != 0
            or self.peaks.alpha != 0.5
        ):
            raise ValueError("Requires 16-row late compiled equalization")
        g, d, r, f, p = args[:5]
        shape = (self.first_count + (0 if self.late_x else self.tokens)) // 4
        self.scan(x, g, d, r, p).launch(
            grid=(shape, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(p, f, True).launch(
            grid=(1 if self.late_x else 2, 1, 1), block=(256, 1, 1), stream=stream
        )
        self.overlap(x, args).launch(
            grid=(self.mixed + self.packs, 1, 1), block=(512, 1, 1), stream=stream
        )
        if cutlass.const_expr(self.first_gate):
            self.down.kernel(d, args[10:15]).launch(
                grid=(self.n * self.chunk // 4096, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )
        else:
            self.gate.kernel(g, args[5:10]).launch(
                grid=(2 * self.n * self.chunk // 4096, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def overlap(self, x, args):
        g, d, r = args[:3]
        block = cute.arch.block_idx()[0]
        # The cumulative number of scan CTAs changes by zero or one.
        # This partitions the grid without a queue or any cross-CTA barrier.
        total = self.mixed + self.packs
        if cutlass.const_expr(total * self.mixed >= 2**31):
            a = Int32(Int64(block) * self.mixed // total)
            b = Int32(Int64(block + 1) * self.mixed // total)
        else:
            a = block * self.mixed // total
            b = (block + 1) * self.mixed // total
        if a != b:
            i = a * 16 + cute.arch.warp_idx()
            if cutlass.const_expr(self.first_gate):
                self.publish(x, d, r, args[3], i, 3)
            else:
                self.publish(x, g, r, args[3], i, 1)
        else:
            if cutlass.const_expr(self.first_gate):
                self.gate.pack_block(g, args[5:10], block - a)
            else:
                self.down.pack_block(d, args[10:15], block - a)

    @cute.jit
    def publish(self, x, w, r, f, i, other: cutlass.Constexpr):
        # Each CTA covers 16 rows on only one side of the boundary.
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        peak = Float32(0)
        dst = Int32(other)
        if i < self.tokens:
            dst = Int32(0)
            amax = self.peaks.peak(x, i, self.peaks.k)
            if lane == 0:
                eq = cute.arch.fmin(
                    cute.arch.fmax(amax, Float32(2**-12), nan=True),
                    Float32(2**12),
                    nan=True,
                )
                eq = nvvm.inline_ptx_hl(
                    "sqrt.rn.f32 {$w0}, {$r0};",
                    write_only_types=[Float32],
                    read_only_args=[eq],
                )
                r[i] = eq
                peak = nvvm.inline_ptx_hl(
                    "div.full.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Float32],
                    read_only_args=[amax, eq],
                )
        else:
            peak = self.peaks.peak(
                w, self.second_count - 1 - (i - self.tokens), self.chunk
            )
        bits = peak.bitcast(Int32) & 0x7FFFFFFF
        if cutlass.const_expr(self.cta):
            shared = cutlass.memory.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout(16)
            )
            if lane == 0:
                shared[tid // 32] = bits
            cute.arch.sync_threads()
            bits = _warp_max(shared[lane % 16])
        stride = 512 if self.cta else 32
        if tid % stride == 0:
            val = cute.arch.fmax(
                bits.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            nvvm.inline_ptx_hl(
                "red.global.max.u32 [{$r0}], {$r1};",
                read_only_args=[f.iterator + dst, val.bitcast(Int32)],
            )


@dataclass(frozen=True)
class WarpAtomic(Atomic):
    cta = False


def run(
    idx, reverse=False, selection=None, atomic=False, *, contexts=None, overrides=None
):
    shape, nv, mx = whichtest(idx)
    plan = SiTUExpertSchedule(**nv)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    graphs, checks = {}, {}
    variants = ["static4", "static1", "static2", "dynamic1", "dynamic2"]
    if plan.gate == "register":
        variants = ["static4"]
    if atomic:
        variants = [
            k + str(u)
            for k in ("cta", "warp")
            for u in ([4] if plan.gate == "register" else [1, 4])
        ]
    if selection:
        variants = [selection]
    if contexts:
        nv["overlap_scan"] += "_cta"
        plan = SiTUExpertSchedule(**nv)
        variants = list(contexts)
    if selection == "joint":
        # Compare against the actual preceding schedule from the coverage
        # table. Keep both phases, including the exact MXFP8 plan, together.
        label = {
            1: "fma_panels/freg0",
            6: "fma_panels/freg0",
            3: "retention/evreg0",
            0: "bank_scales/blockreg0",
            5: "bank_scales/blockreg0",
        }[idx]
        rows = json.loads(Path(f"docs/nvfp4_goal/{label}.json").read_text())
        prior = next(r for r in rows if r["shape"] == list(shape))
        if json.loads(json.dumps(mx.to_dict())) != prior["mx"]:
            raise ValueError("Changed MXFP8 comparison")
        nv = prior["nv"]
        plan = SiTUExpertSchedule(**nv)
        overrides = {"joint": {"joint_scatter": True}}
    if selection == "fma":
        nv["overlap_scan"] += "_stream" if idx in (3, 6) else "_cta"
        plan = SiTUExpertSchedule(**nv)
        if not plan.down_panel or plan.gate != "tma":
            raise ValueError("Use a benchmark with a TMA gate and a down panel")
        overrides = {"fma": {"gate": "fma", "wide_down": True}}
    if selection == "stream":
        plan = SiTUExpertSchedule(
            **(nv | {"overlap_scan": nv["overlap_scan"] + "_cta"})
        )
        nv["overlap_scan"] += "_stream"
        registered = SiTUExpertSchedule(**nv)
    if selection == "registered":
        nv["overlap_scan"] += "_cta"
        registered = SiTUExpertSchedule(**nv)
    variants_by_key = {"base": plan}
    for name in variants:
        edit = (overrides or {}).get(name)
        variants_by_key[name] = SiTUExpertSchedule(**(nv | edit)) if edit else plan
    order = ["base", *variants, "mx"]
    for key in reversed(order) if reverse else order:

        def layer(x, g, w, v, key=key):
            if key == "mx":
                return dynamic("mx", mx, x, g, w, (ids, v, inv))
            if key in ("registered", "stream"):
                return dynamic("nv", registered, x, g, w, (ids, v, inv))
            return dynamic("nv", variants_by_key[key], x, g, w, (ids, v, inv))

        torch.compiler.reset()
        op = Static if key.startswith("static") else situ_overlap.Overlap
        if key.startswith("cta"):
            op = Atomic
        if key.startswith("warp"):
            op = WarpAtomic
        unroll = int(key[-1]) if key in variants and key[-1].isdigit() else None
        with (
            patch.object(situ_overlap, "Overlap", op),
            gate_schedule(unroll),
            contexts[key]() if contexts and key in contexts else nullcontext(),
        ):
            torch.manual_seed(321)
            graphs[key] = capture(layer, args, dy)
    for key in [*graphs, *reversed(graphs)]:
        torch.manual_seed(321)
        checks.setdefault(key, []).append(screen(graphs[key], ref))
        print(idx, key, checks[key][-1][0], flush=True)
    for seed in (671, 672, 673):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        for key in ["base", *variants]:
            torch.manual_seed(seed)
            f, b, y, grads = graphs[key]
            f.replay()
            b.replay()
            if key == "base":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close(
                    (y, grads), graphs["base"][2:], atol=0, rtol=0
                )
    pick = min(variants, key=lambda key: sum(t[0][0] for t in checks[key]))
    pairs = {}
    for arm in ("mx", "base") if reverse else ("base", "mx"):
        pair = measure({"mx": graphs[arm], "nv": graphs[pick]}, ("mx", "nv"), 12)
        ratios, gain = speed(pair["groups"])
        pairs[arm] = dict(pair, ratios=ratios, speedup=gain)
        print(idx, pick, arm, gain, flush=True)
    return dict(
        shape=shape,
        nv=nv | (overrides or {}).get(pick, {}),
        mx=mx.to_dict(),
        checks=checks,
        choice=pick,
        incumbent=pairs["base"],
        **pairs["mx"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--selection",
        choices=[
            "registered",
            "joint",
            "fma",
            "stream",
            "cta4",
            "cta1",
            "warp4",
            "warp1",
            "static4",
            "static2",
            "static1",
            "dynamic1",
            "dynamic2",
        ],
    )
    p.add_argument("--bytes", action="store_true")
    p.add_argument("--atomic", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for i in a.indices:
            if a.bytes:
                for name, cls in [
                    ("static", Static),
                    ("cta", Atomic),
                    ("warp", WarpAtomic),
                ]:

                    def test(*args, cls=cls):
                        with patch.object(situ_overlap, "Overlap", cls):
                            return _overlap_square(*args)

                    rows.append(byte_screen(i, test, name))
            else:
                rows.append(run(i, a.reverse, a.selection, a.atomic))
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
