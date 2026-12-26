"""Repeat a qualified timing pair for 32 consecutive steps per sample."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from . import report_tail_fast as report

perf = report.perf
REPS = 32


def run(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    ref = report.read(reference)
    if ref["board"] != perf.job.board():
        raise ValueError("Changed GPU")
    cfg = argparse.Namespace(**ref["setup"])
    cfg.layout = perf.layers.Layout(**cfg.layout)
    cfg.profile = False
    steps = perf.WARM + 16 * REPS
    corpus = np.load(perf.job.TOKENS, mmap_mode="r")
    block = 513 * cfg.batch
    if len(corpus) < (steps + 10 + 8) * block:
        raise ValueError("Insufficient holdout")
    held = torch.as_tensor(corpus[-8 * block :].astype(np.int64), device="cuda").view(
        8, cfg.batch, 513
    )
    original = perf.Runner.finish

    def finish(self, profile):
        result = original(self, profile)
        if result["init"] != ref["models"][self.mode]["init"]:
            raise ValueError("Changed initialization")
        rng = torch.cuda.get_rng_state()
        # Only the final evaluation is outside the timed replay sequence.
        with torch.no_grad():
            self.model.eval()
            score = torch.stack(
                [torch.stack(perf.job.metrics(self.model, b)) for b in held]
            ).mean(0)
        if not rng.equal(torch.cuda.get_rng_state()) or not score.isfinite().all():
            raise ValueError("Invalid validation")
        result["validation"] = score.tolist()
        print("HOLDOUT", self.mode, score.tolist(), flush=True)
        return result

    with (
        TemporaryDirectory() as tmp,
        patch.object(perf, "STEPS", steps),
        patch.object(perf, "REPS", REPS),
        patch.object(perf.Runner, "finish", finish),
    ):
        cfg.dest = Path(tmp) / "result.json"
        perf.run(cfg)
        data = json.loads(cfg.dest.read_text())
    data["setup"]["dest"] = str(dest)
    data.update(
        heldout=perf.job.digest([held]),
        control=sha256(reference.read_bytes()).hexdigest(),
        driver=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
