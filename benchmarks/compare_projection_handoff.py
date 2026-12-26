"""Compare D512 O with an early pack trigger. Keep the four-plan searches."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_projection_wave as wave
from .probe_projection_handoff import P, Trigger, gemm


def dependent(p, k, stages, epi, slots):
    if (p, k, epi, slots) != (P, 128, (64, 64), 2):
        raise ValueError("Unexpected projection geometry")
    return gemm(stages, True)


def registered(x, w, *, stages, dw):
    return wave.direct_projection(
        x, w, fwd=f"handoff_{stages}", dw=dw, parallel="dw_first"
    )


def run(reverse, runtime=False):
    if runtime:
        with patch.object(wave, "wave", registered):
            doc = wave.run(reverse)
    else:
        with (
            patch.object(wave, "FastPack", lambda *a: Trigger(*a, 8, "early")),
            patch.object(wave, "compile_wave", dependent),
        ):
            doc = wave.run(reverse)
    doc["runtime"] = runtime
    doc["wave"] = "8-warp early trigger with cooperative 4x2 TMA"
    doc["torch"] = str(torch.__version__)
    doc["device"] = torch.cuda.get_device_name()
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--runtime", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(json.dumps(run(a.reverse, a.runtime), allow_nan=False) + "\n")
