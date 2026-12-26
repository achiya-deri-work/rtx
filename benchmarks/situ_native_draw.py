"""Benchmark-only ATen uniform reservations and CuTe reconstruction on SM120."""

from functools import lru_cache
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int32, Uint32, cute

from rtx.kernels.nvfp4_rng import philox4x32
from rtx.kernels.situ_eden import Prepare

from .situ_axis_rng import Inline


@lru_cache(maxsize=1)
def prepare():
    from torch.utils.cpp_extension import load

    if not str(torch.__version__).startswith("2.15.0+cu132"):
        raise RuntimeError("Native draws are tied to the studied Torch CUDA build")
    load(
        name="rtx_study_draw_215",
        sources=[str(Path(__file__).with_suffix(".cu").resolve())],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_120,code=sm_120"],
        is_python_module=False,
    )


@torch.library.custom_op(
    "rtx_study::native_draw",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.nondeterministic_seeded,),
)
def draw(n: int, signs: int, device: torch.device) -> torch.Tensor:
    return torch.ops.rtx_study._native_draw_impl(n, signs, device)


@draw.register_fake
def fake(n, signs, device):
    return torch.empty(signs + 4, device=device, dtype=torch.float32)


def thread_count(device, size):
    props = torch.cuda.get_device_properties(device)
    return 256 * min(
        (size + 255) // 256,
        props.multi_processor_count * (props.max_threads_per_multi_processor // 256),
    )


@cute.jit
def at_uniform(key, index, threads: cutlass.Constexpr):
    # Every physical thread emits a float4, spaced by the ATen grid size.
    # The first 64 bits of the counter count packets. The second 64 bits
    # select the thread, whose index fits in 32 bits for these workloads.
    row = index // threads
    lane = row % 4
    tid = index - row * threads
    lo = Uint32(key[2])
    counter = lo + Uint32(row // 4)
    hi = Uint32(key[3])
    if counter < lo:
        hi += Uint32(1)
    words = philox4x32(key, counter, hi, tid)
    word = words[0]
    for j in cutlass.range_constexpr(1, 4):
        if lane == j:
            word = words[j]
    # curand_uniform4 maps to (0,1]. ATen sends rounded ones back to zero.
    value = word.to(Float32) * Float32(2.0**-32) + Float32(2.0**-33)
    if value == Float32(1.0):
        value = Float32(0.0)
    return value


class NativeRound(Inline):
    def __init__(self, base, offset, threads):
        Prepare.__init__(self, *base._compile_key)
        self.offset, self.threads = offset, threads
        self._compile_key = (*self._compile_key, offset, threads)

    @cute.jit
    def sample(self, uniforms, index):
        return at_uniform(uniforms, index, self.threads)


class DebugDraw:
    def __init__(self, threads):
        self.threads = threads

    @cute.jit
    def __call__(self, key, args, m: Int32, k: Int32, stream):
        self.run(key, args[0], m).launch(
            grid=(256, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def run(self, key, output, n: Int32):
        b, _, _ = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        for i in cutlass.range(b * 128 + t, n, 256 * 128, unroll=1):
            output[i] = at_uniform(key, i, self.threads)
