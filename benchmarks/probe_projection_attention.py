"""Fixed-shape BF16 MHA64 producer and dynamic training O projection on SM120.

Only this probe extends O storage. The CuTe epilogue writes the exact same BF16
O plus packed X and native scales into disjoint regions. Never share a compiled
kernel or cache key with the ordinary attention interface.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx import fp8
from rtx._fa4.interface import _flash_attn_fwd
from rtx._fa4.sm120 import runtime
from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.projection_pipeline import Pipeline
from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.fp4 import _packed_fp4_view
from rtx.kernels import projection_pipeline as pipe
from rtx.kernels.eden_projection import HandoffPack
from rtx.kernels.mxfp8_quant import MXFP8QuantKernel

from .tail_fast_rope import Pair
from .tune_eden_projection import schedules

SHAPE = (8, 512, 8, 64)
SIZE = 4096 * 512
UNROLL = 16
MX = schedules(1, fp8.MXFP8Problem(4096, 512, 512))[0]


class Adjacent(HandoffPack):
    @cute.jit
    def _peak(self, values, square: cutlass.Constexpr):
        peak = Int32(0)
        for i in cutlass.range_constexpr(8):
            peak = cutlass.max(peak, values[i].bitcast(Int32) & 0x7FFFFFFF)
        return cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1)).bitcast(Float32)

    @cute.jit
    def _candidate(self, values, factor, square: cutlass.Constexpr):
        loss, word = self._local_candidate(values, factor)
        return loss + cute.arch.shuffle_sync_bfly(loss, 1), word


class Producer(runtime.FlashAttentionForwardSm120):
    @cute.jit
    def epilogue(
        self,
        acc_O,
        lse,
        mO,
        mLSE,
        sO,
        seqlen,
        gmem_tiled_copy_O,
        tma_atom_O,
        tiled_mma,
        tidx,
        m_block,
        head_idx,
        batch_idx,
        split_idx=0,
        single_split_out=None,
    ):
        super().epilogue(
            acc_O,
            lse,
            mO,
            mLSE,
            sO,
            seqlen,
            gmem_tiled_copy_O,
            tma_atom_O,
            tiled_mma,
            tidx,
            m_block,
            head_idx,
            batch_idx,
        )
        thr = gmem_tiled_copy_O.get_slice(tidx)
        source = thr.partition_S(sO)
        coords = thr.partition_S(cute.make_identity_tensor((self.tile_m, 64)))
        frag = cute.make_fragment_like(source, self.dtype)
        cute.autovec_copy(source, frag)
        q = cute.recast_ptr(mO.iterator, dtype=Uint8) + SIZE * 2
        codec = Adjacent(512, True)
        for r in cutlass.range_constexpr(cute.size(frag.shape[1])):
            row, col = coords[0, r, 0]
            row = batch_idx * 512 + m_block * self.tile_m + row
            col = head_idx * 64 + col
            offset = row * 512 + col
            values = cute.make_rmem_tensor(8, Float32)
            for i in cutlass.range_constexpr(8):
                values[i] = frag[i, r, 0].to(Float32)
            if cutlass.const_expr(self.mode == "nv"):
                word, scale = codec.encode46(values, Float32(1 / 128), False)
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[q + offset // 2, word],
                )
                if col % 16 == 0:
                    nvvm.inline_ptx_hl(
                        "st.global.u8 [{$r0}], {$r1};",
                        read_only_args=[
                            q + SIZE // 2 + codec.scale_offset(offset, 512),
                            Int32(scale),
                        ],
                    )
            else:
                peak = codec._peak(values, False).bitcast(Int32)
                peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 2))
                code, inv = self.mx._scale_from_amax(peak.bitcast(Float32))
                words = cute.make_rmem_tensor(2, Int32)
                for j in cutlass.range_constexpr(2):
                    word = Int32(0)
                    for l in cutlass.range_constexpr(2):
                        i = j * 4 + l * 2
                        pair = nvvm.inline_ptx_hl(
                            "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r1};",
                            write_only_types=[Int16],
                            read_only_args=[values[i + 1] * inv, values[i] * inv],
                        )
                        word |= (Int32(pair) & 65535) << (l * 16)
                    words[j] = word
                nvvm.inline_ptx_hl(
                    "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
                    read_only_args=[q + offset, words[0], words[1]],
                )
                if col % 32 == 0:
                    physical = (
                        (row // 128 * 4 + col // 128) * 512
                        + row % 32 * 16
                        + row // 32 % 4 * 4
                        + col // 32 % 4
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u8 [{$r0}], {$r1};",
                        read_only_args=[
                            q + SIZE + physical,
                            Int32(code.bitcast(Uint8)),
                        ],
                    )


def storage(mode, device):
    sizes = {"plain": (0, 0), "nv": (SIZE // 2, SIZE // 16), "mx": (SIZE, SIZE // 32)}
    lengths = (2 * SIZE, *sizes[mode], 256)
    buf = torch.full((sum(lengths),), 0xA5, device=device, dtype=torch.uint8)
    o, q, s, guard = buf.split(lengths)
    return o.view(torch.bfloat16).view(SHAPE), q, s, guard


def producer(mode, qkv, tile):
    assert all(t.shape == SHAPE and t.dtype == torch.bfloat16 for t in qkv)
    o, q, s, guard = storage(mode, qkv[0].device)
    lse = torch.empty(8, 8, 512, dtype=torch.float32, device=o.device)
    cache = {}
    original = runtime.Sm120ForwardHost.make_kernel
    config = {}

    def make(*args, **kw):
        kernel = original(*args, **kw)
        assert not (kernel.is_split_kv or kernel.pack_gqa or 512 % kernel.tile_m)
        config.update(tile=[kernel.tile_m, kernel.tile_n], threads=kernel.num_threads)
        if mode != "plain":
            kernel.__class__ = Producer
            kernel.mode = mode
            kernel.mx = MXFP8QuantKernel(4096, 512, MX.quant)
        return kernel

    def run():
        with (
            patch.object(_flash_attn_fwd, "compile_cache", cache),
            patch.object(runtime.Sm120ForwardHost, "make_kernel", staticmethod(make)),
        ):
            _flash_attn_fwd(
                *qkv, return_lse=True, out=o, lse=lse, pack_gqa=False, tile_mn=tile
            )

    run()
    assert len(cache) == 1 and config
    print(mode, config)
    return run, (o, lse, q, s, guard), config


def inputs(seed):
    torch.manual_seed(seed)
    src = torch.randn(8, 512, 1536, device="cuda").bfloat16()
    phase = torch.outer(
        torch.arange(512, device="cuda").float(),
        10000 ** (-torch.arange(32, device="cuda") / 32),
    )
    return Pair.apply(src, src.new_ones(2, 64), phase.cos(), phase.sin(), 8)


def check(a, b, label):
    x, y = [t.view(torch.uint8).flatten() for t in (a, b)]
    assert torch.equal(x, y), (label, (x != y).sum().item(), x[:12], y[:12])


def projection(mode, x, w, stripe, packed=None):
    out = torch.empty_like(x)
    if mode == "mx":
        run = fp8._build_prequant_runner(x, w, fp8._intern_prequant_config(MX))
        if packed is None:
            return lambda x=x: run(x, w, out), (out, run.qx, run.sx)
        q, s = [
            b.view(t.dtype).view_as(t)
            for b, t in zip(packed, (run.qx, run.sx), strict=True)
        ]
        weight = fp8.compile_mxfp8_quant(512, 512, MX.resolved_weight_quant())

        def mx():
            weight(w, run.qw, run.sw)
            run.gemm(q, run.qw, s, run.sw, out)

        return mx, (out, q, s)
    q, s, qw, sw, f = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
    if packed is not None:
        q, s = [b.view(t.dtype).view_as(t) for b, t in zip(packed, (q, s), strict=True)]
    cfg = Pipeline(stages=2, unroll=3, stripe=stripe)
    gemm = pipe.compile_product(
        NVFP4Problem(4096, 512, 512), cfg.gemm(), x.device.index
    )

    def nv(x=x):
        pipe.launch(
            pipe.Pack(512, True, 8, True),
            4096 if packed is None else 0,
            512,
            x,
            w,
            f,
            q,
            s,
            qw,
            sw,
        )
        gemm(
            _packed_fp4_view(q),
            _packed_fp4_view(qw),
            s.view(-1, 4, 1024),
            sw.view(-1, 4, 1024),
            out,
            f,
        )

    return nv, (out, q, s)


def graph(*calls):
    for _ in range(3):
        for op in calls:
            op()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for op in calls * UNROLL:
            op()
    return g.replay


def prepare(tile, stripe):
    qkv = inputs(741)
    w = torch.randn(512, 512, device="cuda").mul_(0.02).bfloat16()
    fa = {m: producer(m, qkv, tile) for m in ("plain", "nv", "mx")}
    records = {}
    owners = []
    graphs = {m: graph(p[0]) for m, p in fa.items()}
    att_args = [x.detach().transpose(1, 2).requires_grad_() for x in qkv]

    def sdpa():
        return (
            torch.nn.functional.scaled_dot_product_attention(*att_args)
            .transpose(1, 2)
            .view(4096, 512)
        )

    anchor = sdpa()
    assert anchor.is_contiguous()
    graphs["sdpa"] = graph(sdpa)
    for mode in ("nv", "mx"):
        for path in ("plain", mode, "sdpa"):
            name = path + "_" + mode
            if path == "sdpa":
                # Same SDPA dispatch and training saves as the model, then the low-level GEMM.
                fn, result = projection(mode, anchor.detach(), w, stripe)
                owners.append(fn)
                fn()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(UNROLL):
                        value = sdpa()
                        fn(value.detach())
                records[name] = (value, result)
                graphs[name] = g.replay
            else:
                op, (o, _lse, q, s, _), _ = fa[path]
                fn, result = projection(
                    mode, o.view(4096, 512), w, stripe, (q, s) if path == mode else None
                )
                records[name] = (fn, result)
                graphs[name] = graph(op, fn)

    def verify(seed):
        for dst, src in zip(qkv, inputs(seed), strict=True):
            dst.copy_(src)
        w.normal_(std=0.02)
        ref, stats, *_ = fa["plain"][1]
        for mode in ("nv", "mx"):
            for path in ("plain", mode, "sdpa"):
                graphs[path + "_" + mode]()
            other, lse, _q, _s, guard = fa[mode][1]
            check(ref, other, "O")
            check(stats, lse, "LSE")
            assert guard.eq(0xA5).all()
            for a, b, label in zip(
                records["plain_" + mode][1],
                records[mode + "_" + mode][1],
                ["Y", "codes", "scales"],
                strict=True,
            ):
                check(a, b, (mode, label))
            att, y = records["sdpa_" + mode]
            actual = sdpa()
            check(att, actual, "SDPA")
            direct, expected = projection(mode, actual.detach(), w, stripe)
            direct()
            check(y[0], expected[0], "SDPA+projection")
        err = (
            ref.float().view_as(actual) - actual.float()
        ).norm() / actual.float().norm()
        print("checked", seed, err.item())
        assert err < 0.01
        return err.item()

    # Retain every captured allocation including independent V storage.
    return graphs, verify, fa["plain"][2], (records, fa, anchor, owners)


def run(args):
    start = perf_counter()
    tile = tuple(args.tile) if args.tile else None
    graphs, verify, cfg, _keep = prepare(tile, 1 if args.reverse else 2)
    errors = [verify(s) for s in (742, 743, 744)]
    result = {
        "config": cfg,
        "calls_per_graph": UNROLL,
        "seeds": [742, 743, 744] if args.check else [742, 743, 744, 745],
        "reverse": args.reverse,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "setup_s": perf_counter() - start,
        "torch": torch.__version__,
        "sdpa_rel_l2": errors,
        "measurements": {},
    }
    if not args.check:
        from paired_bench import measure

        pairs = [
            ("plain", "nv"),
            ("plain", "mx"),
            ("plain_nv", "nv_nv"),
            ("plain_mx", "mx_mx"),
            ("plain_mx", "plain_nv"),
            ("sdpa_mx", "sdpa_nv"),
            ("sdpa_nv", "plain_nv"),
            ("mx_mx", "plain_nv"),
        ]
        for a, b in pairs:
            if args.reverse:
                a, b = b, a
            info = {
                "A": a,
                "B": b,
                "shape": SHAPE,
                "command": sys.argv,
                "uuid": result["device"],
            }

            def preheat(_a=a, _b=b):
                for _ in range(24):
                    graphs[_a]()
                    graphs[_b]()
                torch.cuda.synchronize()

            data = measure(
                graphs[a],
                graphs[b],
                metadata=info,
                repeats=8,
                gap=args.gap,
                warmup=10,
                observe=preheat,
            )
            result["measurements"][a + "-" + b] = data
            print(
                a,
                b,
                [
                    round(
                        1000 / UNROLL * median(v for g in data["groups"] for v in g[k]),
                        3,
                    )
                    for k in "AB"
                ],
            )
            args.out.write_text(json.dumps(result, indent=2) + "\n")
        errors.append(verify(745))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tile", type=int, nargs=2, choices=(64, 128))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--gap", type=float, default=4.0)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
