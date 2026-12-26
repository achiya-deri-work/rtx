"""Validate complete D512 trajectories against the deterministic Torch Muon controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import direct_scale_duration as study
from . import grouped_projection_muon as grouped
from . import muon_projection_replay as harness
from . import save_projection_states as saved

BASE = Path("docs/nvfp4_goal/projection_direct")


def train(out, seed, report, tokens):
    source = sha256(Path(grouped.__file__).read_bytes()).hexdigest()
    controls = BASE / "muon_replay"
    history = BASE / "duration"
    runs = []
    for case in ("base", "mx") if seed == 711 else ("mx", "base"):
        for replay in (False, True) if seed == 711 else (True, False):
            ref = harness.run(controls, history, case, seed, tokens, True, replay)
            if not report and saved.board() != ref["board_hash"]:
                raise ValueError("Wrong board for this seed")
            label = "replay" if replay else "direct"
            path = study.path(out / label, case, seed)
            existing = path.exists()
            with patch.object(study.train, "HiddenMuon", grouped.GroupedHiddenMuon):
                run = harness.run(
                    out, history, case, seed, tokens, report or existing, replay
                )
            if not report and not existing:
                run["grouped_source"] = source
                path.write_text(json.dumps(run, allow_nan=False, indent=2) + "\n")
            if run["grouped_source"] != source:
                raise ValueError("Changed implementation")
            harness.validate(ref, run)
            runs.append(run)
            print(
                "EXACT",
                seed,
                case,
                label,
                harness.rate(ref),
                harness.rate(run),
                run["state_hash"],
                flush=True,
            )
    study.match(runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=(711, 712))
    p.add_argument("--report", action="store_true")
    p.add_argument("--tokens", type=Path, default=saved.TOKENS)
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with (
        saved.recipe(),
        torch.no_grad() if a.report else torch.cuda.stream(torch.cuda.Stream()),
    ):
        train(a.out, a.seed, a.report, a.tokens)
