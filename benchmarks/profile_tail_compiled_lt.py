"""Check the joint full-model compiler and cuBLASLt optimizer experiment."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import profile_tail_fullgraph as compiled
from . import tail_fast_lt as lt

perf = compiled.perf


def run(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    control = json.loads(reference.read_text())
    orig = reference.parent.parent / reference.name
    if control["control"] != sha256(orig.read_bytes()).hexdigest():
        raise ValueError("Changed underlying layer plan")
    solver = lt.DenseSolver()
    group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
    layout = perf.layers.Layout(**control["setup"]["layout"])
    for shape in lt.geometry(layout):
        solver.prepare(shape, group)
    if not solver.plans:
        raise ValueError("No improvement in solver")
    with TemporaryDirectory() as tmp, patch.object(perf.fast, "orthogonalize", solver):
        out = Path(tmp) / "probe.json"
        compiled.run(orig, out)
        trial = json.loads(out.read_text())
    for mode, model in trial["models"].items():
        for key in ("init", "rng", "scores", "end"):
            if model[key] != control["models"][mode][key]:
                raise ValueError(("Changed full-model trajectory", mode, key))
    trial["setup"]["dest"] = str(dest)
    trial.update(
        solver=list(solver.meta.values()),
        compiled_control=sha256(reference.read_bytes()).hexdigest(),
        solver_source=sha256(
            Path(__file__).read_bytes()
            + Path(lt.__file__).read_bytes()
            + Path(lt.__file__).with_name("sparse_muon_lt.py").read_bytes()
        ).hexdigest(),
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x") as f:
        json.dump(trial, f, indent=1, allow_nan=False)
    print("MATCH", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
