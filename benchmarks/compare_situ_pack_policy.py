"""Compare forward and saved weight residency inside the E128 update."""

import argparse
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.kernels import situ_square_weights as square
from rtx.kernels.situ_square_weights import StreamingSquareWeights

from . import compare_situ_bank_priority as screen
from .situ_h128_muon import Schedule, solve

pub = screen.grid.pub

EARLY = screen.KEEP.replace("evict_last", "evict_first")
NORMAL = StreamingSquareWeights.forward_store


class SaveCold(StreamingSquareWeights):
    backward_scale_store = backward_store = EARLY


class UseNow(SaveCold):
    forward_scale_store = forward_store = screen.KEEP


class OnlyPayload(SaveCold):
    forward_store = screen.KEEP
    backward_scale_store = NORMAL


class SplitCold(StreamingSquareWeights):
    backward_store = screen.KEEP
    forward_scale_store = forward_store = EARLY


class Payload(StreamingSquareWeights):
    forward_store = screen.KEEP


class Scale(StreamingSquareWeights):
    forward_scale_store = screen.KEEP


class Relax(StreamingSquareWeights):
    forward_store = forward_scale_store = screen.KEEP.replace("1.0;", "0.5;")


class CuTeUpdate(pub.Update):
    @torch.no_grad()
    def __call__(self, grads):
        if self.optimizer != "cute":
            return super().__call__(grads)
        norm = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
        )
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        self.step.add_(1.0)
        for i, (p, m, g, first) in enumerate(
            zip(self.params, self.masters, grads, self.first, strict=True)
        ):
            look = torch.empty_like(g)
            pub.launch(pub.FullMomentum(), p.numel(), 1, first, g, clip, look)
            matrices = look.view(-1, 128, p.shape[-1]) if i == 0 else look
            solve(
                matrices,
                m,
                p,
                self.banks[i] if self.collect else None,
                self.rates,
                schedule=Schedule(gram_k=32),
            )
        return norm


PLANS = {
    "release": (screen.KeepTranspose, screen.KeepForward),
    "dx_release": (screen.KeepTranspose, screen.KeepForward),
    "dx_only": (screen.KeepTranspose, StreamingSquareWeights),
    "dx_drop": (screen.KeepTranspose, Payload),
    "dx_relax": (screen.KeepTranspose, Relax),
    "down_release": (StreamingSquareWeights, screen.KeepForward),
    "split": (screen.KeepTranspose, screen.KeepForward),
    "cold": (SaveCold, SaveCold),
    "now": (UseNow, UseNow),
    "payload": (OnlyPayload, OnlyPayload),
    "split_cold": (SplitCold, UseNow),
    "gate": (UseNow, StreamingSquareWeights),
    "down": (StreamingSquareWeights, UseNow),
    "forward": (screen.KeepForward, screen.KeepForward),
    "value": (Payload, Payload),
    "scale": (Scale, Scale),
    "relax": (Relax, Relax),
}


def candidate(mode, plans, work, ref, optimizer):
    observed = set()

    def construct(*args):
        gate = args[2]
        observed.add(gate)
        return PLANS[mode][0 if gate else 1](*args)

    compiler = screen.nvfp4_gemm.compile_nvfp4_grouped_gemm
    drop_dx = mode in ("release", "dx_release", "dx_only", "dx_drop", "dx_relax")
    drop_down = mode in ("release", "down_release")
    released = set()

    def compile_gemm(*args, **kwargs):
        gemm = compiler(*args, **kwargs)
        kind = kwargs.get("outer_factor_mode")
        dx = kind == "expert_row"
        down = kwargs.get("wide_panel") and kind == "pair"
        if not ((drop_dx and dx) or (drop_down and down)):
            return gemm

        def apply(*operands):
            gemm(*operands)
            bank = operands[1].view(torch.uint8)
            assert bank.is_contiguous() and bank.data_ptr() % 128 == 0
            assert bank.numel() == (12 if dx else 3) * 1024**2
            released.add("dx" if dx else "down")
            screen.launch(screen.Release(), bank.numel(), 1, bank, bank)

        return apply

    with (
        patch.object(square, "StreamingSquareWeights", construct),
        patch.object(screen.nvfp4_gemm, "compile_nvfp4_grouped_gemm", compile_gemm),
    ):
        run = screen.grid.build(mode, plans, work, ref, optimizer, "registered")
    assert observed == {False, True}
    assert ("dx" in released) == drop_dx and ("down" in released) == drop_down
    return run


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    with (
        patch.object(screen, "candidate", candidate),
        patch.object(pub, "Update", CuTeUpdate),
    ):
        result = screen.compare(
            args.opt, args.modes, args.pair, args.reverse, args.pressure
        )
    for k, ms in result["screen_ms"].items():
        print(
            k,
            "us",
            [round(median(t) * 1e3, 2) for t in zip(*ms, strict=True)],
            flush=True,
        )
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opt", choices=("adamw", "muon", "cute"))
    p.add_argument("modes", nargs="+", choices=PLANS)
    p.add_argument("--pair", choices=PLANS)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--pressure", action="store_true")
    args = p.parse_args()
    if args.pair and args.pair not in args.modes:
        p.error("Pair must be screened")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
