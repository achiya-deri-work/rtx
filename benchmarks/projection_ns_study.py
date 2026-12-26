"""Deterministic Muon ablation. Change only the Newton-Schulz depth on Q/K/V/O."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import direct_scale_duration as study
from . import muon_projection_replay as replay
from . import save_projection_states as saved
from .report_eden_duration import paired
from .report_eden_matrix import write

LABEL = "logical_qkv_o_ns3_gate_up_down_ns5_nesterov_0.95_match_rms_adamw"


class ProjectionMuon(study.train.HiddenMuon):
    def __init__(self, model, masters):
        super().__init__(model, masters)
        names = {
            id(w): k
            for (k, _), w in zip(model.named_parameters(), masters, strict=True)
        }
        if len(self.muon.param_groups) != 1:
            raise ValueError("Unexpected Muon groups")
        original = self.muon.param_groups[0]
        groups = []
        for w, parts in self.slices:
            name = names[id(w)]
            if name.endswith(("qkv_proj.weight", "out_proj.weight")):
                depth = 3
            elif name.endswith(("gate_up_proj.weight", "down_proj.weight")):
                depth = 5
            else:
                raise ValueError(name)
            if not groups or groups[-1]["ns_steps"] != depth:
                groups.append({**original, "params": [], "ns_steps": depth})
            groups[-1]["params"].extend(parts)
        if [id(w) for g in groups for w in g["params"]] != [
            id(w) for w in original["params"]
        ]:
            raise ValueError("Muon matrix order changed")
        if [(g["ns_steps"], len(g["params"])) for g in groups] != [(3, 4), (5, 3)] * 6:
            raise ValueError("Expected six Q/K/V/O and gate/up/down groups")
        self.muon.param_groups[:] = groups


def candidate(root, history, mode, seed, tokens, report):
    path = study.path(root / "replay", mode, seed)
    fingerprint = sha256(Path(__file__).read_bytes()).hexdigest()
    if not path.exists() and not report:
        with patch.object(study.train, "HiddenMuon", ProjectionMuon):
            result = replay.run(root, history, mode, seed, tokens, False, True)
        # The original training harness hardcodes its NS5 label. Replace
        # it on these private results and validate against the actual groups.
        result["optim_recipe"]["muon"] = LABEL
        result["projection_ns_source"] = fingerprint
        path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    run = json.loads(path.read_text())
    control = study.load(history, mode, seed)
    study.match([run, control])
    if (
        run["optim_recipe"] != {**control["optim_recipe"], "muon": LABEL}
        or run["projection_ns_source"] != fingerprint
        or run["digest"] != study.source()
        or run["strategy"] != mode
        or run["board_hash"] != control["board_hash"]
        or run["script_hash"] != sha256(Path(replay.__file__).read_bytes()).hexdigest()
        or run["dispatch"] != "replay"
        or not run["deterministic"]
        or run["fill_uninitialized"]
        or run["warmup"] != 8
        or run["replays"] != study.STEPS - 8
    ):
        raise ValueError("Wrong optimizer intervention")
    return run


def run(out, history, old, shard, tokens):
    report = shard is None
    pairs = []
    curves = []
    study.controls(history)
    for i, seed in enumerate(study.SEEDS):
        if not report and i % 2 != shard:
            continue
        controls = old if i < 2 else out / "ns5"
        data = {}
        for ns in (5, 3) if i in (0, 3) else (3, 5):
            for mode in ("mx", "base") if i % 2 == 0 else ("base", "mx"):
                if (
                    not report
                    and study.load(history, mode, seed)["board_hash"] != saved.board()
                ):
                    raise ValueError("Wrong device")
                if ns == 5:
                    existing = study.path(controls / "replay", mode, seed).exists()
                    r = replay.run(
                        controls,
                        history,
                        mode,
                        seed,
                        tokens,
                        report or existing or i < 2,
                        True,
                    )
                else:
                    r = candidate(out / "ns3", history, mode, seed, tokens, report)
                data[ns, mode] = r
                print("DONE", seed, ns, mode, r["records"][-1]["native"], flush=True)
        study.match(list(data.values()))
        if (
            len({r["rng_hash"] for r in data.values()}) != 1
            or len({r["board_hash"] for r in data.values()}) != 1
        ):
            raise ValueError("Generator or board differs")
        for mode in ("mx", "base"):
            if (
                data[3, mode]["records"][0]["native"]
                != data[5, mode]["records"][0]["native"]
            ):
                raise ValueError("Initialization differs")
        for ns in (3, 5):
            curve, stats = paired(data[ns, "mx"], data[ns, "base"])
            pairs.append({"ns": ns, "seed": seed, **stats})
            curves.extend({"ns": ns, "seed": seed, **point} for point in curve)
    if report:
        write(out, "pairs", pairs)
        write(out, "trajectory", curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("old", type=Path)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--shard", type=int, choices=(0, 1))
    opts.add_argument("--report", action="store_true")
    p.add_argument("--tokens", type=Path, default=saved.TOKENS)
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with (
        saved.recipe(),
        torch.cuda.stream(torch.cuda.Stream())
        if a.shard is not None
        else torch.no_grad(),
    ):
        run(a.out, a.history, a.old, a.shard, a.tokens)
