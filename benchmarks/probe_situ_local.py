"""Screen dense SiTU dHidden schedules against paired_evict at identical precision."""

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path
from statistics import median

import cutlass
import torch
from cutlass import BFloat16, Float4E2M1FN, Float32, cute

from rtx import experimental_situ_eden as eden
from rtx.kernels import situ_eden_adjoint as adj


class Cooperative(adj.Hidden):
    num_warp_groups = 1
    num_threads_per_wg = 256
    mma_warp_shape = (4, 2, 1)
    single_turn = True
    defer_store_tail = True
    static_registers = True
    threads_per_cta = 288
    launch_unroll = 4
    math_unroll = 3


@cute.jit
def slot(r, c):
    # Four 16-column strips, eight adjacent rows per warp, reused transposed.
    return r * 64 + (((c % 16) * 4 + c // 16) ^ ((r % 8) * 4) ^ (r // 16))


class Local(Cooperative, adj.Codec):
    glu_scratch_elems = 4096
    beta = 4.0
    linear_beta = 25.0
    rotation_size = 16
    vpl = 16
    ptx_pairs = False
    refine = True
    _values = adj.NVFP4SiTUKernel._values
    _tanh = adj.NVFP4SiTUKernel._tanh
    unroll = 2
    warp_only = False

    @cute.jit
    def sync(self):
        if cutlass.const_expr(self.warp_only):
            cute.arch.sync_warp()
        else:
            cute.arch.barrier(barrier_id=6, number_of_threads=256)

    @cute.jit
    def address(self, r, c):
        if cutlass.const_expr(self.warp_only):
            bank = (
                c % 2
                + (c // 8 % 2) * 2
                + (c // 4 % 2) * 4
                + (c // 2 % 2) * 8
                + ((c // 32) ^ (c // 4 % 2)) * 16
            )
            idx = (r * 2 + c // 16 % 2) * 32 + (bank ^ (r % 16))
        else:
            idx = slot(r, c)
        return idx

    @cute.jit
    def store_glu(self, acc, coords, out, args, tile, wg, scratch):
        factors, eq, pre, sx, sw, tx, qw, tw = args
        qx = cute.make_tensor(out.iterator, cute.make_layout(self.m * self.n))
        factor = factors[0] * factors[1]
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.warp_only):
            rr = tid // 32 % 4 * 16
            r = rr + tid // 2 % 16
            c = tid % 2 * 32 + tid // 128 * 16
            cc = tid % 16 + tid // 16 % 2 * 32 + tid // 128 * 16
        else:
            r = tid // 4
            c = tid % 4 * 16
            rr = tid % 4 * 16
            cc = tid // 4 % 8 + tid // 32 * 8
        row = tile[0] * 64 + r
        col = tile[1] * 64 + c
        for j in cutlass.range_constexpr(cute.size(acc)):
            scratch[self.address(coords[j][0], coords[j][1])] = acc[j] * factor
        self.sync()
        a = cute.make_rmem_tensor(16, Float32)
        b = cute.make_rmem_tensor(16, Float32)
        eqval = eq[row]
        sign = Float32(1)
        if sw[row % 128] < Float32(0.5):
            sign = Float32(-1)
        for chunk in cutlass.range_constexpr(2):
            at = adj.offset(row, col + chunk * 8, self.n)
            words = adj.nvvm.inline_ptx_hl(
                adj.vector_load_ptx(8, "b32", True),
                write_only_types=[cutlass.Uint32] * 8,
                read_only_args=[pre.iterator + at * 2],
            )
            for j in cutlass.range_constexpr(8):
                g = cutlass.Uint16(words[j]).bitcast(BFloat16).to(Float32)
                u = cutlass.Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
                _, dg, du = self._values(g, u)
                dh = scratch[self.address(r, c + chunk * 8 + j)]
                a[chunk * 8 + j] = (dh * dg) * eqval
                b[chunk * 8 + j] = (dh * du) * eqval
        self.sync()
        for half in cutlass.range(0, 2, unroll=self.unroll):
            v = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                value = a[j]
                if half == 1:
                    value = b[j]
                scratch[self.address(r, c + j)] = value * sign
                if sx[(col + j) % 128] < Float32(0.5):
                    value = -value
                v[j] = value
            self.wide_eden(
                v, sx, qx, tx, row * 2 * self.n + half * self.n + col, presigned=True
            )
            self.sync()
            t = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                t[j] = scratch[self.address(rr + j, cc)]
            self.sync()
            self.wide_eden(
                t,
                sw,
                qw,
                tw,
                (tile[1] * 64 + cc + half * self.n) * self.m + tile[0] * 64 + rr,
                presigned=True,
            )


@lru_cache(maxsize=32)
def build(m, h, k, name):
    family, tile, stages, stripe = name.split("_")
    cfg = adj.pingpong_config(fp4=True, tile_k=int(tile), swizzle=int(stripe))
    cls = {
        "warp": Local,
        "warp1": Local,
        "local": Local,
        "loop": Local,
        "coop": Cooperative,
        "dual": adj.Hidden,
    }[family]
    op = cls(adj.NVFP4Problem(m, h, k), cfg, outer_factor_mode="pair")
    op.ab_stage = int(stages)
    if op.single_turn:
        op.blocks = op.count

    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def vector(t, n):
        return cute.runtime.make_fake_tensor(t, (n,), stride=(1,), assumed_align=4)

    out = matrix(Float32, m, h)
    args = vector(Float32, 2)
    if isinstance(op, Local):
        op.tiles_m = m // 64
        op.tiles_n = h // 64
        op.count = op.blocks = op.tiles_m * op.tiles_n
        op.tile_shape_mnk = (64, 64, cfg.tile_k)
        op.unroll = 1 if family in ("loop", "warp1") else 2
        op.warp_only = family.startswith("warp")
        out = matrix(cutlass.Uint8, m, h)
        args = (
            args,
            vector(Float32, m),
            matrix(BFloat16, m, 2 * h),
            vector(Float32, 128),
            vector(Float32, 128),
            vector(BFloat16, m * h // 8),
            vector(cutlass.Uint8, m * h),
            vector(BFloat16, m * h // 8),
        )
    return cute.compile(
        op,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, h, k),
        adj._fake_nvfp4_scales(m, k, cfg),
        adj._fake_nvfp4_scales(h, k, cfg),
        out,
        args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


original = eden._run_product
mode = "adjoint_paired_evict"


def product(name, a, b, sa, sb, factors, aux):
    if name == "prior":
        return original(a, b, sa, sb, factors, aux, mode, 16, False, 1, 16, False, True)
    m, h, k = a.size(0), b.size(0), a.size(1) * 2
    out = eden._product_fake(a, b, sa, sb, factors, aux, mode, 16)
    if name.startswith("panel"):
        eden._launch_hidden_panels(
            a,
            b,
            sa,
            sb,
            factors,
            aux,
            out,
            1,
            int(name[5:]),
            corrected=False,
            stream=True,
        )
        return out
    from rtx.kernels.mxfp8_saved import launch

    fn = build(m, h, k, name)
    args = (
        eden._packed_fp4_view(a),
        eden._packed_fp4_view(b),
        sa.view(m // 128, k // 128, 1024),
        sb.view(h // 128, k // 128, 1024),
    )
    if name.startswith(("local", "loop", "warp")):
        fn(*args, out[0].view(m, h), (factors, *aux, *(t.view(-1) for t in out[1:])))
        return out
    dz = a.new_empty((m, h), dtype=torch.float32)
    fn(*args, dz, factors)
    deriv = adj.Derivative(
        "paired",
        32,
        threads=256,
        vpl=16,
        rotation_size=16,
        refine=True,
        wide_loads=True,
        capacity=m,
        stream_reads=True,
    )
    launch(deriv, m, h, dz, *aux, *out)
    return out


def run(d, names):
    m, h, k = 8192, d * 5 // 2, d
    torch.manual_seed(102)

    def quant(rows):
        return torch.randint(
            256, (rows, k // 2), device="cuda", dtype=torch.uint8
        ), torch.full((rows, k // 16), 0.125, device="cuda").to(torch.float8_e4m3fn)

    a, sa = quant(m)
    b, sb = quant(h)
    aux = [
        torch.rand(m, device="cuda") + 0.5,
        torch.randn((m, 2 * h), device="cuda", dtype=torch.bfloat16),
        torch.rand(128, device="cuda"),
        torch.rand(128, device="cuda"),
    ]
    inputs = (a, b, sa, sb, torch.tensor([0.137, 0.509], device="cuda"), aux)
    arms = {}
    for name in ["prior", *names]:
        product(name, *inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            values = product(name, *inputs)
        graph.replay()
        torch.cuda.synchronize()
        arms[name] = (graph, values)
        print(name, flush=True)
    errors = {}
    for case in ("normal", "zeros", "changed"):
        if case == "zeros":
            a[::5].zero_()
            aux[1][::3].zero_()
        if case == "changed":
            for x in (a, b):
                x.random_(0, 256)
            for x in (sa, sb):
                x.copy_(torch.rand(x.shape, device=x.device))
            aux[1].normal_()
            aux[2].uniform_()
            aux[3].uniform_()
        for key, (graph, values) in arms.items():
            graph.replay()
            if key == "prior":
                continue
            counts = [
                (x.view(torch.uint8) != y.view(torch.uint8)).sum().item()
                for x, y in zip(arms["prior"][1], values, strict=True)
            ]
            if any(counts):
                errors.setdefault(key, {})[case] = counts
    print("differences", errors, flush=True)
    times = {key: [] for key in arms if key not in errors}
    rng = random.Random(241)
    for j in range(20):
        for key in rng.sample(list(times), len(times)):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            graph = arms[key][0]
            start.record()
            for _ in range(40):
                graph.replay()
            end.record()
            end.synchronize()
            if j >= 4:
                times[key].append(start.elapsed_time(end) * 1000 / 40)
    print(sorted((round(median(v), 3), k) for k, v in times.items()))
    return {
        "width": d,
        "shape": (m, h, k),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "us": times,
        "differing_bytes": errors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d", type=int, choices=(512, 1024))
    p.add_argument("file", type=Path)
    p.add_argument("schedules", nargs="*")
    args = p.parse_args()
    if args.file.exists():
        raise FileExistsError(args.file)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(
            args.d,
            args.schedules
            or [
                "panel4096",
                "panel2048",
                "dual_128_4_1",
                "dual_256_2_2",
                "coop_128_3_1",
                "coop_128_4_2",
                "coop_256_2_1",
                f"coop_256_2_{args.d * 5 // 256}",
            ],
        )
    with args.file.open("x") as f:
        json.dump(result, f, allow_nan=False)
