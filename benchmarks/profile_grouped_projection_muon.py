"""Interleave stock and grouped optimizers with identical full steps and phase boundaries."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import profile_projection_muon as timing
from . import train_grouped_projection_muon as training
from .profile_eden_factorial import BATCH, ORDERS, compare_states, sample, summary

LABELS = ("stock", "grouped")


def measure(pairs, reverse):
    rows = []
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        for j, label in enumerate(order):
            cases = list(pairs)
            s = (j + 2 * i) % len(cases)
            cases = cases[s:] + cases[:s]
            if i in (1, 2):
                cases.reverse()
            index = int(label == "B") ^ reverse
            for case in cases:
                elapsed = sample(pairs[case][index], BATCH)
                rows.append(
                    {
                        "case": case,
                        "group": i,
                        "slot": j,
                        "opt": LABELS[index],
                        "ms": elapsed,
                    }
                )
    tables = {}
    for case, pair in pairs.items():
        compare_states(pair)

        def observations(opt, g=None, key=case):
            return [
                r["ms"]
                for r in rows
                if r["case"] == key
                and r["opt"] == opt
                and (g is None or r["group"] == g)
            ]

        stats = {opt: summary(observations(opt)) for opt in LABELS}
        gains = [
            median(observations("stock", g)) / median(observations("grouped", g))
            for g in range(4)
        ]
        tables[case] = {
            **stats,
            "groups": gains,
            "gain": 1 / median(1 / x for x in gains),
            "steps": pair[0].position,
        }
        print("SPEED", case, tables[case], flush=True)
    return rows, tables


def run(out, reverse):
    study = timing.study
    seed = 712 if reverse else 711
    cfg = study.load(training.BASE / "duration", "mx", seed)
    args = study.parameters(Path("."), study.NAME, "muon", "mx", steps=study.STEPS)
    ids = study.make_ids(args, training.saved.TOKENS, False)
    if cfg["board_hash"] != training.saved.board():
        raise ValueError("Expected the matched HOME board")
    pairs = {}
    for case in ("base", "mx") if reverse else ("mx", "base"):
        for replay in (True, False) if reverse else (False, True):
            key = case + ("_replay" if replay else "_direct")
            pair = {}
            for opt in reversed(LABELS) if reverse else LABELS:
                cls = (
                    training.grouped.GroupedHiddenMuon
                    if opt == "grouped"
                    else study.train.HiddenMuon
                )
                with patch.object(study.train, "HiddenMuon", cls):
                    pair[opt] = timing.Runner(ids, case, cfg, replay)
            pair = [pair[k] for k in LABELS]
            compare_states(pair)
            checks = [sample(r, 3, verify=True) for r in pair]
            torch.testing.assert_close(*checks, rtol=0, atol=0)
            compare_states(pair)
            print("VALIDATED", key, flush=True)
            pairs[key] = pair
    samples, tables = measure(pairs, reverse)
    phases = {}
    for case, pair in pairs.items():
        phases[case] = {
            name: timing.phases(runner, case.endswith("replay"))
            for name, runner in zip(LABELS, pair, strict=True)
        }
        compare_states(pair)
        print(
            "PHASE",
            case,
            *[phases[case][k]["gpu"]["adamw"] for k in LABELS],
            flush=True,
        )
    for case in ("base", "mx"):
        compare_states([pairs[case + "_replay"][1], pairs[case + "_direct"][1]])
    data = {
        "seed": seed,
        "reverse": reverse,
        "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(),
        "source": study.source(),
        "optimizer": sha256(Path(training.grouped.__file__).read_bytes()).hexdigest(),
        "batch": BATCH,
        "samples": samples,
        "tables": tables,
        "phases": phases,
    }
    with out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with training.saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        run(a.output, a.reverse)
