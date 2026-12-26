"""Trace the last complete update in the verified token-panel comparison."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import train_d512_adjoint as train

study = train.study
perf = study.perf
root = study.ROOT / "adjoint"


def run(name, dest):
    original = perf.Runner.advance
    seen = []

    def advance(r):
        if r.n != perf.STEPS - 1:
            return original(r)
        torch.cuda.synchronize()
        if not seen:
            torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range("step/" + r.mode):
            original(r)
            torch.cuda.synchronize()
        seen.append(r.mode)
        if len(seen) == 2:
            torch.cuda.cudart().cudaProfilerStop()

    with TemporaryDirectory() as tmp, patch.object(perf.Runner, "advance", advance):
        result = Path(tmp) / "trace.json"
        train.run(study.ROOT.parent / name, root / name, result)
        r = json.loads(result.read_text())
    control = json.loads((root / "lt" / name).read_text())
    if sorted(seen) != ["mx", "nv"] or any(
        r[k] != control[k] for k in ("board", "selection", "frozen", "tokens")
    ):
        raise ValueError("Changed graph")
    with dest.open("x") as f:
        json.dump(
            {
                "seen": seen,
                "board": r["board"],
                "control": train.frozen.digest(root / "lt" / name),
                "solver": r["solver"],
                "verified": {k: v["end"] for k, v in r["models"].items()},
                "source": train.frozen.digest(Path(__file__)),
            },
            f,
            indent=1,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["d512-m8-1", "d512-m16-1", "d512-m32-0"])
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.case + ".json", a.dest)
