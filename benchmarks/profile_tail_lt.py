"""Check tuned zero-workspace Muon products against a frozen full training sequence."""

import argparse
import json
import time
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
    ref = report.read(reference)
    cfg = argparse.Namespace(**ref["setup"])
    cfg.layout = perf.layers.Layout(**cfg.layout)
    if cfg.optimizer != "muon" or ref["board"] != perf.job.board():
        raise ValueError("Expected same-device Muon reference")
    start = time.monotonic()
    bank = lt.DenseSolver()
    group = torch.optim.Muon([torch.zeros(1, 1, device="cuda")]).param_groups[0]
    for shape in lt.geometry(cfg.layout):
        bank.prepare(shape, group)
    if not bank.plans:
        raise ValueError("No validated improvement")
    preparation = time.monotonic() - start
    apply = perf.layers.apply

    def reuse(model, mode, tokens, tune):
        if tune:
            raise ValueError("Expected a frozen plan")
        record = ref["models"][mode]["plans"]

        def plans(mode, role, width):
            plan = record[role]
            spec = plan["specs"][plan["index"]]
            return (tuple(spec) if isinstance(spec, list) else spec,)

        with patch.object(perf.layers, "plans", plans):
            return apply(model, mode, tokens, False)

    with (
        TemporaryDirectory() as tmp,
        patch.object(perf.layers, "apply", reuse),
        patch.object(perf.fast, "orthogonalize", bank),
    ):
        cfg.tune = False
        cfg.dest = Path(tmp) / "probe.json"
        perf.run(cfg)
        r = json.loads(cfg.dest.read_text())
    if r["tokens"] != ref["tokens"]:
        raise ValueError("Changed input")
    for mode, model in r["models"].items():
        expected = ref["models"][mode]
        for key in ("init", "scores", "end", "rng"):
            if model[key] != expected[key]:
                raise ValueError(("Changed trajectory", mode, key))
        if model["phases"]["verified"] != expected["phases"]["verified"]:
            raise ValueError(("Changed state after 63 training steps", mode))
    r["setup"]["dest"] = str(dest)
    r.update(
        solver=list(bank.meta.values()),
        solver_s=preparation,
        control=sha256(reference.read_bytes()).hexdigest(),
        solver_source=sha256(
            Path(__file__).read_bytes()
            + Path(lt.__file__).read_bytes()
            + Path(lt.__file__).with_name("sparse_muon_lt.py").read_bytes()
        ).hexdigest(),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(r, f, indent=1, allow_nan=False)
    print("VERIFIED", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
