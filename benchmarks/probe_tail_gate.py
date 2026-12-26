"""Screen gate/up pack candidates at the same four-seed pre-step states."""

import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_gate_scale as grid
from . import tail_step_loss as probe

edges = probe.edges
original = edges.policy
identity = probe.source
DEST = probe.DEST / "gate"
CASES = ("nv", "situ_dw", "full_x", "full_w", *(k + "_xw" for k in grid.POLICIES))


def source():
    return sha256(
        Path(__file__).read_bytes() + identity().encode() + grid.source().encode()
    ).hexdigest()


@contextmanager
def policy(model, case):
    if case in ("nv", "situ_dw"):
        with original(model, case):
            yield
        return
    if case not in CASES:
        raise ValueError(case)
    with grid.packing(*case.split("_")):
        yield


def validate(root=DEST):
    for seed in probe.study.SEEDS:
        for n in probe.s.STEPS:
            name = f"{seed}-{n}.json"
            ref = json.loads((probe.DEST / name).read_text())
            data = json.loads((root / name).read_text())
            if data["meta"] != {**ref["meta"], "source": source()}:
                raise ValueError("Different snapshot or batch")
            controls = [r for r in ref["rows"] if r["case"] in ("nv", "situ_dw")]
            if [r for r in data["rows"] if r["case"] in ("nv", "situ_dw")] != controls:
                raise ValueError("Changed control")
            if [(r["batch"], r["draw"], r["case"]) for r in data["rows"]] != [
                (b, d, c)
                for b in range(probe.BATCHES)
                for d in range(probe.DRAWS)
                for c in CASES
            ]:
                raise ValueError("Incomplete grid")
            for i in range(0, len(data["rows"]), len(CASES)):
                group = data["rows"][i : i + len(CASES)]
                if any(
                    v["rel_master"] <= 0 or v["train_loss"] == group[0]["train_loss"]
                    for v in group[2:]
                ):
                    raise ValueError("Inactive intervention")
            yield from ({"step": n, "seed": seed, **r} for r in data["rows"])


def report():
    from . import report_tail_step_loss as audit

    data = list(validate())
    per, summary = audit.summarize([{**r, "control": "nv"} for r in data])
    audit.write(DEST / "seeds.csv", per)
    audit.write(DEST / "summary.csv", summary)
    for r in summary:
        print(
            r["step"],
            r["case"],
            *[round(r[k] * 1e6, 1) for k in ("actual", "lo", "hi", "linear")],
            r["lower"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path, nargs="?")
    p.add_argument("--shard", type=int, choices=(0, 1))
    a = p.parse_args()
    if a.states is None and a.shard is None:
        report()
    elif a.shard is None or a.states is None:
        p.error("Provide states and shard")
    else:
        probe.study.tail_grid.setup()
        DEST.mkdir(exist_ok=True)
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            patch.object(edges, "policy", policy),
            patch.object(edges, "CASES", CASES),
            patch.object(probe, "source", source),
        ):
            ids = probe.job.eden_matrix.make_ids(
                probe.study.CONFIG, probe.job.TOKENS, False
            )
            new = probe.fresh()
            for seed in probe.study.SEEDS[a.shard :: 2]:
                probe.run(a.states, DEST, seed, ids, new)
