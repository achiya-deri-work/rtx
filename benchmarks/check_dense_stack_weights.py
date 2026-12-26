"""Link the two dense training archives to their packed inference evaluations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from .check_deep_e128_restart import fingerprint
from .report_dense_eden_stack import ROOT
from .snapshot_masked_dense import stack_state
from .train_dense_situ import digest


def check(path, width, opt):
    folder = ROOT / ("stack" if width == 512 else "stack1024")
    raw = (folder / f"{opt}.json").read_bytes()
    record = json.loads(raw)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    stack_state(state, record["train"])
    tensors = fingerprint(enumerate(state["optimizer"]))
    mark = record["restart"]["marks"][0]
    assert (
        tensors == mark["state"]
        and fingerprint([("cuda", state["rng"])]) == mark["rng"]
    )
    weights = digest(state["model"].values())
    if opt == "adamw":
        prior = json.loads((ROOT / f"d{width}/inference.timed.json").read_bytes())
        assert prior["meta"]["weights"] == weights
    return {"state": tensors, "weights": weights, "source": sha256(raw).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(512, 1024))
    for name in ("adamw", "muon", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report = {opt: check(getattr(a, opt), a.width, opt) for opt in ("adamw", "muon")}
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
