"""Schedule screen for E32 gradient packing with unchanged 4/6 and MS-EDEN."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import cutlass
from cutlass import BFloat16, Float32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels import eden_direct, eden_dx_fit

from .probe_eden_pack import FastPack


class GuardedInput(eden_dx_fit.InputGradient):
    zero_safe = True


class Refined(eden_direct.RoundAxes):
    variant = "rcp"
    _local_candidate = FastPack._local_candidate


class Native(Refined):
    variant = "bf"


@dataclass(frozen=True)
class Columns(eden_direct.RoundAxes):
    cols: int
    packed: bool

    @cute.jit
    def mask(self, row, group):
        if cutlass.const_expr(self.packed):
            if cutlass.const_expr(self.cols == 32):
                return row // 2 % 8 ^ ((row // 16) * 4)
            if cutlass.const_expr(self.cols == 64):
                return row % 8 ^ ((row // 16) * 8)
            return row % 4 ^ (group // 4 * 4)
        return (
            (row % (512 // self.cols))
            ^ (group // 2 * 8)
            ^ ((row // 16) * (self.cols // 4))
        )

    @cute.jit
    def column(self, x, q, s, outer, m, k, block, scratch):
        tid = cute.arch.thread_idx()[0]
        cols = cutlass.const_expr(self.cols)
        rows = cutlass.const_expr(2048 // self.cols)
        row = block // (k // cols) * rows
        col = block % (k // cols) * cols
        lr = tid // (cols // 16)
        group = tid % (cols // 16)
        at = (row + lr) * k + col + 16 * group
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + at],
        )
        sw = self.mask(lr, group)
        for j in cutlass.range_constexpr(8):
            if cutlass.const_expr(self.packed):
                scratch[lr * (cols // 2) + ((group * 8 + j) ^ sw)] = words[j].bitcast(
                    Float32
                )
            else:
                scratch[lr * cols + ((group * 16 + 2 * j) ^ sw)] = (
                    Uint16(words[j]).bitcast(BFloat16).to(Float32)
                )
                scratch[lr * cols + ((group * 16 + 2 * j + 1) ^ sw)] = (
                    Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
                )
        cute.arch.sync_threads()
        t = cute.make_rmem_tensor(16, Float32)
        local = tid % (rows // 16) * 16
        axis = tid // (rows // 16)
        for j in cutlass.range_constexpr(16):
            rm = self.mask(local + j, axis // 16)
            if cutlass.const_expr(self.packed):
                pair = scratch[(local + j) * (cols // 2) + ((axis // 2) ^ rm)].bitcast(
                    Uint32
                )
                t[j] = Uint16(pair >> (axis % 2 * 16)).bitcast(BFloat16).to(Float32)
            else:
                t[j] = scratch[(local + j) * cols + (axis ^ rm)]
        self.encode(t, q, s, (col + axis) * m + row + local, m, outer)


@contextmanager
def schedule(key):
    with ExitStack() as stack:
        for k in key.split("+"):
            if k == "base":
                continue
            if k == "zero":
                stack.enter_context(
                    patch.object(eden_dx_fit, "InputGradient", GuardedInput)
                )
            elif k in ("rcp", "bf"):
                stack.enter_context(
                    patch.object(
                        eden_direct, "RoundAxes", Refined if k == "rcp" else Native
                    )
                )
            elif k[0] in ("p", "c") and int(k[1:]) in (32, 64, 128):
                stack.enter_context(
                    patch.object(
                        eden_direct,
                        "RoundAxes",
                        partial(Columns, cols=int(k[1:]), packed=k.startswith("p")),
                    )
                )
            else:
                raise ValueError(k)
        yield


@contextmanager
def projection_capture(key):
    from collections import Counter

    from rtx.kernels import mxfp8_saved

    from .compare_e32_saves import pack_rotary

    counts = Counter()
    original = mxfp8_saved.launch

    def record(op, rows, width, *args):
        if isinstance(op, GuardedInput):
            counts[str(width)] += 1
        return original(op, rows, width, *args)

    with ExitStack() as stack:
        if "zero" in key.split("+"):
            stack.enter_context(schedule("zero"))
            stack.enter_context(patch.object(mxfp8_saved, "launch", record))
        rotary = "rotary" in key.split("+")
        if rotary:
            compiler = stack.enter_context(pack_rotary(1))
        yield counts
        if rotary:
            counts["rotary"] = compiler.counts["rotary"]
            assert counts["rotary"] == 6
        if "zero" in key.split("+"):
            assert counts["512"] >= 6 and (
                counts["1536"] == 0 if rotary else counts["1536"] >= 6
            ), counts
