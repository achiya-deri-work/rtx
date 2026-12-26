"""Replay a complete tuned D512 training run with validated cuBLASLt Muon plans."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import report_tail_fast as report
from . import tail_fast_lt as lt

perf = report.perf


def run(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    report.learning(reference)
    ref = json.loads(reference.read_text())
    if ref["board"] != perf.job.board():
        raise ValueError("Expected the original training board")
    solver = lt.DenseSolver()
    group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
    for shape in lt.geometry(perf.layers.Layout()):
        solver.prepare(shape, group)
    if not solver.plans:
        raise ValueError("No validated improvement")
    original = perf.layers.apply

    def reuse(model, mode, tokens, tune):
        def plans(mode, role, width):
            p = ref["plans"][role]
            spec = p["specs"][p["index"]]
            return (tuple(spec) if isinstance(spec, list) else spec,)

        with patch.object(perf.layers, "plans", plans):
            return original(model, mode, tokens, False)

    with (
        TemporaryDirectory() as tmp,
        patch.object(perf.layers, "apply", reuse),
        patch.object(perf.fast, "orthogonalize", solver),
    ):
        out = Path(tmp) / "trial.json"
        report.train.train(ref["mode"], ref["seed"], out)
        record = json.loads(out.read_text())
    for key in ("final", "rng", "init", "tokens", "heldout"):
        if record[key] != ref[key]:
            raise ValueError(("State mismatch", key))
    for a, b in zip(record["records"], ref["records"], strict=True):
        if any(a[k] != b[k] for k in a.keys() | b.keys() if k != "seconds"):
            raise ValueError(("Changed trajectory", a["step"]))
    record.update(
        solver=list(solver.meta.values()),
        control=sha256(reference.read_bytes()).hexdigest(),
        solver_source=sha256(
            Path(__file__).read_bytes()
            + Path(lt.__file__).read_bytes()
            + Path(lt.__file__).with_name("sparse_muon_lt.py").read_bytes()
        ).hexdigest(),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(record, f, indent=1, allow_nan=False)
    print("MATCH", dest, record["steady_tps"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
