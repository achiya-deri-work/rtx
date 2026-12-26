"""E32 transposed dY experiments, reusing the exact MS-EDEN codec.

One CTA owns 64 consecutive expert slots and C columns. Each lane reads
16 FP32 channels, rounds them to BF16, folds the sign into eight words
and publishes those words to an XOR-swizzled shared row. The CTA barrier
precedes reading a 16-slot RHT column per lane. Four lanes own successive
16-slot blocks, covering 32 contiguous bytes of the transposed payload.
Width 512 and capacities 512/1024 leave no tail in either dimension.
"""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Uint16, Uint32, cute

from rtx.experimental_ms_eden import _launch_paired
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_scatter_dy import ScatterRow
from rtx.kernels.situ_token_tile import TokenTile, round16

from .situ_wide_dy import Packed


@dataclass(frozen=True)
class Safe(TokenTile):
    zero_safe = True


@dataclass(frozen=True)
class Slab(Safe):
    ptx_pairs: bool = False
    use_zeros: bool = True

    @property
    def zero_safe(self):
        return self.use_zeros

    def __post_init__(self):
        if (
            self.cols not in (16, 32, 64, 128)
            or self.width != 512
            or self.capacity not in (512, 1024)
            or self.threads != self.cols * 4
            or self.stripe not in (0, 128, 256)
        ):
            raise ValueError(
                "Expected 64 expert rows and one 16-value block per thread"
            )

    @cute.kernel
    def kernel(self, x, args):
        signs, q, tmp, index = args
        c = self.cols
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        row0 = block // (512 // c) * 64
        col0 = block % (512 // c) * c
        if cutlass.const_expr(self.stripe > 0):
            tiles = self.stripe // c
            row0 = block // tiles % (self.capacity // 2) * 64
            col0 = (
                block // (tiles * (self.capacity // 2)) * self.stripe
                + block % tiles * c
            )
        row = tid // (c // 16)
        col = tid % (c // 16) * 16
        slot = row0 + row
        token = index[slot]
        mask = Uint32(0)
        if signs[slot % 128] < Float32(0.5):
            mask = Uint32(0x80008000)
        words = cute.make_rmem_tensor(8, Uint32)
        words.fill(mask)
        if (token >= 0) & (token < self.capacity * 8):
            round16(x, token * 512 + col0 + col, words, mask)
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout(32 * c)
        )
        # offset common to the eight stores, XOR is a per-row permutation
        s = (row // (128 // c) % 4) ^ ((row // 16) * min(4, c // 8))
        for j in cutlass.range_constexpr(8):
            scratch[row * (c // 2) + ((col // 2 + j) ^ s)] = words[j]
        cute.arch.sync_threads()
        axis = tid // 4
        base = tid % 4 * 16
        vals = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(16):
            r = base + j
            sw = (r // (128 // c) % 4) ^ ((r // 16) * min(4, c // 8))
            bits = scratch[r * (c // 2) + ((axis // 2) ^ sw)]
            vals[j] = Float32(Uint16(bits >> ((axis % 2) * 16)).bitcast(BFloat16))
        cap = self.capacity
        dst = (row0 // cap * 512 + col0 + axis) * cap + row0 % cap + base
        self.wide_eden(vals, signs, q, tmp, dst, presigned=True)


def select(c, key):
    if key == "current":
        return TokenTile(512, c, 64, 128)
    if key in ("safe128", "safe256"):
        return Safe(512, c, 64, int(key[4:]))
    kind, w, stripe = key.split("_")
    if kind not in ("basic", "pair", "safe", "fast"):
        raise ValueError("Unknown slab codec")
    return Slab(
        512,
        c,
        int(w),
        4 * int(w),
        stripe=int(stripe),
        ptx_pairs=kind in ("pair", "fast"),
        use_zeros=kind in ("safe", "fast"),
    )


def prepare(g, inv, index, signs, out, key):
    n, d = g.shape
    assert n in (4096, 8192) and d == 512 and g.data_ptr() % 32 == 0
    assert g.is_contiguous() and inv.shape == (n, 4) and index.shape == (4 * n,)
    key, _, row = key.partition("/")
    tile = select(n // 8, key)
    scatter = Packed(d, 4, True, group=int(row)) if row else ScatterRow(d, 4, True)

    def rows():
        launch(scatter, n, d, g, inv, *out[:2])

    def columns():
        launch(tile, 4 * n, d, g, signs, *out[2:], index)

    _launch_paired(
        rows, columns, (g, signs, index, *out[2:]), g.device, caller_first=False
    )
