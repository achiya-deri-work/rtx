"""D512 O. Replay the four-plan compiled comparison with cooperative TMA."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_projection_wave as baseline
from .probe_projection_cooperative import compile_cooperative


def cooperative(p, k, ab, epi, stages):
    if (k, epi, stages) != (128, (64, 64), 2) or ab not in (3, 4):
        raise ValueError("Unexpected one-wave projection plan")
    return compile_cooperative(p, k, ab, epi, stages)


def run(reverse):
    # Only substitute the forward GEMM factory. Preserve the prior pack,
    # autograd, RNG, complete MXFP8 control and the original Direct plans.
    with patch.object(baseline, "compile_wave", cooperative):
        result = baseline.run(reverse)
    result["wave"] = "cooperative TMA 4x2 warps, K128, 64x64 stores, two slots"
    result["device"] = str(torch.cuda.get_device_properties(0))
    result["torch"] = str(torch.__version__)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(json.dumps(run(a.reverse), indent=2, allow_nan=False) + "\n")
