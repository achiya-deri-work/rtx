"""Test current BF16 model copy priority uniformly across all three update arms."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels import expert_adamw, expert_muon

from .probe_situ_published_grid import run


@cute.jit
def keep(data, idx, values):
    words = cute.make_rmem_tensor((2,), Uint32)
    for j in cutlass.range_constexpr(2):
        words[j] = nvvm.inline_ptx_hl(
            "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[Uint32],
            read_only_args=[values[2 * j + 1], values[2 * j]],
        )
    nvvm.inline_ptx_hl(
        "{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; "
        "st.global.L2::cache_hint.v2.u32 [{$r0}], { {$r1}, {$r2} }, p; }",
        read_only_args=[data.iterator + idx, words[0], words[1]],
    )


@cute.jit
def release(x, i, v):
    nvvm.inline_ptx_hl(
        "{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0; "
        "st.global.L2::cache_hint.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} }, p; }",
        read_only_args=[x.iterator + i, v[0], v[1], v[2], v[3]],
    )


@contextmanager
def hints(mode):
    with ExitStack() as stack:
        for module in (expert_adamw, expert_muon):
            if mode in ("release", "both"):
                stack.enter_context(patch.object(module, "write_f4", release))
            if mode in ("keep", "both"):
                stack.enter_context(patch.object(module, "store_bf4", keep))
        yield


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("idx", type=int, choices=[3, 6])
    p.add_argument("optimizer", choices=["adamw", "muon"])
    p.add_argument("mode", choices=["base", "release", "keep", "both"])
    p.add_argument(
        "--orders", nargs="+", default=["scatter_last", "reverse_down", "reverse_banks"]
    )
    p.add_argument("--pair", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()), hints(a.mode):
        row = run(a.idx, a.optimizer, a.orders, a.pair, a.reverse)
    a.out.write_text(json.dumps(row | {"cache_policy": a.mode}, indent=2) + "\n")
