"""Add a read-only MXFP8 validation to the two replication seeds."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import situ_live_readout as live
from . import train_situ_average as trial

control = trial.control
signature = control.signature


def replicate(opt, key, seed):
    if key == "mx":
        return original_trial(opt, key, seed)
    archive = trial.study.ROOT / opt / f"finish{seed}.json"
    old = control.study.load(archive)
    assert old["inline"] == signature(trial.reference(opt, key, seed))
    rows = []
    score = trial.study.score
    fn = None

    def extra(trainer, arm):
        nonlocal fn
        reading = score(trainer, arm)
        before = control.digest(arm.model.parameters())
        if fn is None:
            fn = live.job.objective(live.view(arm.model, trainer.a))
        mx = live.read(fn, trainer.held)
        assert torch.equal(arm.rng, torch.cuda.get_rng_state())
        assert before == control.digest(arm.model.parameters())
        i = len(rows) // 2
        mode = "original" if len(rows) % 2 == 0 else "average"
        if mode == "original":
            ref = old["rows"][i]
            assert ref["basis"] == "data" and ref["control"] == reading
            assert mx == ref["readout"]
        rows.append({"step": arm.cursor, "mode": mode, "mx": mx, "weights": before})
        return reading

    with patch.object(trial.study, "score", extra):
        result = original_trial(opt, key, seed)
    assert len(rows) == 10
    result["transfer"] = {
        "protocol": signature(trial.ROOT / "transfer.md"),
        "script": signature(Path(__file__)),
        "live": signature(Path(live.__file__)),
        "archive": signature(archive),
        "scores": rows,
    }
    return result


original_trial = trial.trial

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=("muon", "adamw"))
    parser.add_argument("seeds", nargs="+", type=int, choices=(712, 713))
    parser.add_argument("--out", type=Path, default=trial.ROOT)
    args = parser.parse_args()
    control.settings()
    with (
        patch.object(trial, "trial", replicate),
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        trial.run(args.opt, args.seeds, args.out)
