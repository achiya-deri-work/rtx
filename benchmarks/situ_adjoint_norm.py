"""Diagnostic only. Of four accumulation orders only style 1 matched the sampled Torch norms."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import launch, load_bf4


@cute.jit
def warp_sum(val):
    for i in cutlass.range_constexpr(5):
        val += cute.arch.shuffle_sync_bfly(val, 16 >> i)
    return val


@dataclass(frozen=True)
class Norm:
    threads: int
    style: int

    @cute.jit
    def __call__(self, g, args, m: Int32, n: Int32, stream):
        w, tmp, out = args
        self.partial(g, w, tmp).launch(
            grid=(96 * 512 // self.threads, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )
        self.finish(tmp, out).launch(grid=(2, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.jit
    def sum(self, x, at):
        a, b, c, d = Float32(0), Float32(0), Float32(0), Float32(0)
        for i in cutlass.range(32, unroll=8):
            p, q, r, s = load_bf4(x, at + i * 2048)
            if cutlass.const_expr(self.style == 0):
                a = a + p * p
                a = a + q * q
                a = a + r * r
                a = a + s * s
            elif cutlass.const_expr(self.style == 1 or self.style == 2):
                a += p * p
                b += q * q
                c += r * r
                d += s * s
            else:
                a += p * p + q * q + r * r + s * s
        if cutlass.const_expr(self.style == 2):
            return (a + b) + (c + d)
        return a + b + c + d

    @cute.kernel
    def partial(self, g, w, tmp):
        i = cute.arch.block_idx()[0] * self.threads + cute.arch.thread_idx()[0]
        at = i // 512 * 65536 + i % 512 * 4
        v = Float32(0)
        if i < 64 * 512:
            v = self.sum(g, at)
        else:
            v = self.sum(w, at - 64 * 65536)
        v = warp_sum(v)
        if i % 32 == 0:
            tmp[i // 32] = v

    @cute.kernel
    def finish(self, tmp, out):
        bank = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(64)
        )
        for j in cutlass.range_constexpr(4):
            chunk = 16 * j + tid // 32
            v = Float32(0)
            if (tid % 32 < 16) & (chunk < 64 - bank * 32):
                v = tmp[bank * 1024 + chunk * 16 + tid % 32]
            v = warp_sum(v)
            if tid % 32 == 0:
                scratch[chunk] = v
        cute.arch.sync_threads()
        if tid < 64:
            v = warp_sum(scratch[tid])
            if tid % 32 == 0:
                scratch[tid] = v
        cute.arch.sync_threads()
        if tid == 0:
            out[bank] = nvvm.inline_ptx_hl(
                "sqrt.rn.f32 {$w0}, {$r0};",
                write_only_types=[Float32],
                read_only_args=[scratch[0] + scratch[32]],
            )


def apply(g, w, threads=128, *, style):
    if (
        g.numel() != 64 * 65536
        or w.numel() != 32 * 65536
        or g.device != w.device
        or not g.is_cuda
        or threads not in (64, 128, 256, 512)
        or any(
            not x.is_contiguous() or x.data_ptr() % 8 or x.dtype != torch.bfloat16
            for x in (g, w)
        )
    ):
        raise ValueError("Expected aligned BF16 E32 gradients")
    tmp = g.new_empty(96 * 16, dtype=torch.float32)
    out = tmp.new_empty(2)
    launch(Norm(threads, style), 1, 1, g, w, tmp, out)
    return out


if __name__ == "__main__":
    torch.manual_seed(932)
    with torch.cuda.stream(torch.cuda.Stream()):
        g, w = [
            torch.empty(n * 65536, device="cuda", dtype=torch.bfloat16)
            for n in (64, 32)
        ]

        def ref():
            return torch.stack(torch._foreach_norm([g, w], 2, dtype=torch.float32))

        def run():
            return ref(), *[apply(g, w, 128, style=i) for i in range(4)]

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            values = run()
        fails = torch.zeros((5, 2), device="cuda")
        for i in range(120):
            for v in (g, w):
                v.normal_()
                if i % 2:
                    v.mul_(torch.empty_like(v).uniform_(0.05, 100))
            graph.replay()
            fails += torch.stack(values) != values[0]
        print(torch.stack(values), fails)
