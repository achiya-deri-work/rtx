"""Additional V/O/down pairs and matched-data batch controls for the tail study."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import train_nvfp4_tail as job

ROOT = job.OUT / "grid"
PAIRS = {
    "mx_vo4": job.P("vo", "mx", 4),
    "mx_vd4": job.P("vd", "mx", 4),
    "mx_od4": job.P("od", "mx", 4),
}
ARMS = ("pre", "mx_vod4", *PAIRS)
NATIVE = {8: "screen", 16: "deeper"}


def source():
    return sha256(Path(__file__).read_bytes() + job.source().encode()).hexdigest()


def reference(depth, seed, name="pre"):
    path = job.OUT / NATIVE[depth] / f"{name}-{seed}.json"
    data = json.loads(path.read_text())
    if (
        data["source"] != job.source()
        or data["name"] != name
        or data["depth"] != depth
        or data["seed"] != seed
    ):
        raise ValueError("Invalid screen reference")
    return data


def path(root, depth, batch, policy, seed, arm):
    return root / f"d{depth}-b{batch}-{policy}" / f"{arm}-{seed}.json"


def data(batch):
    ids = job.eden_matrix.make_ids(
        SimpleNamespace(batch=8, seq=512, steps=1000), job.TOKENS, False
    )
    return ids.view(-1, batch, 513)


def run(root, seed, depth, batch, arm, policy="46", extra=None):
    ref = reference(depth, seed)
    dest = path(root, depth, batch, policy, seed, arm)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if ref["board"] != job.board():
        raise ValueError("Wrong GPU for seed")
    metadata = {
        "batch": batch,
        "projection_and_situ": policy,
        "probe": extra,
        "grid": source(),
    }
    if dest.exists():
        if json.loads(dest.read_text())["grid"] != metadata:
            raise ValueError("Changed existing arm")
        return
    ids = data(batch)
    a = SimpleNamespace(depth=depth, steps=8000 // batch, interval=800 // batch)
    if (job.digest([ids[: a.steps]]), job.digest([ids[a.steps :]])) != (
        ref["tokens"],
        ref["heldout"],
    ):
        raise ValueError("Rebatching changed token bytes")
    with patch.dict(job.POLICIES, PAIRS):
        r = job.train(a, arm, seed, ids)
    for k in ("matrices", "init", "tokens", "heldout", "board", "source", "torch"):
        if r[k] != ref[k]:
            raise ValueError(("Changed identity", k))
    if batch == 8 and (
        r["rng"] != ref["rng"]
        or r["records"][0]["common"] != ref["records"][0]["common"]
    ):
        raise ValueError("Changed backward RNG or initial common readout")
    if (
        policy != "46"
        and r["records"][0]["native"]
        == reference(depth, seed, arm)["records"][0]["native"]
    ):
        raise ValueError("Scale intervention inactive")
    r["grid"] = metadata
    with dest.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)


def setup():
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(711, 712))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--stage", choices=("pairs", "batch", "all"), default="all")
    a = p.parse_args()
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for depth in (16, 8):
            if a.stage != "batch":
                for arm in PAIRS:
                    if depth == 8 and arm == "mx_od4":
                        continue
                    run(a.root, a.seed, depth, 8, arm)
            if a.stage != "pairs":
                for arm in ("pre", "mx_vod4"):
                    run(a.root, a.seed, depth, 16, arm)
