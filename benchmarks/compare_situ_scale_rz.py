"""Hold out both E32 sizes and construction orders for directed scale math."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_floor as old
from . import screen_situ_scale_rz as screen

ROOT = Path("docs/nvfp4_goal/scale_rz")
PLAN = "rtd"


def sources(idx):
    return {
        **screen.sources(idx),
        **{
            str(p): old.prior.signature(p)
            for p in (
                Path(__file__).relative_to(Path.cwd()),
                ROOT / "protocol.md",
                Path("rtx/kernels/nvfp4_scale_bits.py"),
            )
        },
    }


def run(idx, reverse, mirror):
    def build(key, *args):
        return screen.build(PLAN if key == old.PLANS[idx] else key, *args)

    with patch.object(old.screen, "build", build):
        d = old.run(idx, reverse, mirror)
    d.update(rz_sources=sources(idx), rz_plan=PLAN, incumbent="cta_low")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for mirror in (False, True):
            for idx in (0, 5) if mirror ^ a.reverse else (5, 0):
                dest = a.out / f"pair_{idx}_{int(mirror)}_{int(a.reverse)}.json"
                if dest.exists():
                    raise FileExistsError(dest)
                d = run(idx, a.reverse, mirror)
                with dest.open("x") as f:
                    json.dump(d, f, allow_nan=False)
