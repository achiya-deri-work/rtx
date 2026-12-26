"""Measure the /6 × last-four interaction on the independent long schedule."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import tail_grid as grid
from . import tail_six as six
from .report_nvfp4_tail import write
from .report_tail_updates import average

job = grid.job
ARMS = ("pre", "mx_vod4")
ROOT = grid.ROOT / "long-six"


def source():
    return sha256(
        Path(__file__).read_bytes() + six.source().encode() + grid.source().encode()
    ).hexdigest()


def ref(seed, arm):
    r = json.loads((job.OUT / "long" / f"{arm}-{seed}.json").read_text())
    if r["source"] != job.source() or (
        r["seed"],
        r["name"],
        r["depth"],
        r["steps"],
    ) != (seed, arm, 16, 3000):
        raise ValueError("Changed long reference")
    return r


def check(r, seed, arm):
    base = ref(seed, arm)
    for key in (
        "seed",
        "name",
        "depth",
        "steps",
        "warm",
        "init",
        "matrices",
        "board",
        "source",
        "torch",
        "policy",
        "rng",
        "tokens",
        "heldout",
        "lr",
        "start",
    ):
        if base[key] != r[key]:
            raise ValueError(("Mismatch", key))
    if (
        r["probe"] != source()
        or r["checks"]["gate_scale_agreement"] < 0.93
        or r["records"][0]["common"] != base["records"][0]["common"]
        or r["records"][0]["native"] == base["records"][0]["native"]
        or [z["step"] for z in r["records"]] != list(range(0, 3001, 100))
    ):
        raise ValueError("Verification failed")


def train(root, seed):
    grid.setup()
    root.mkdir(exist_ok=True, parents=True)
    if ref(seed, "pre")["board"] != job.board():
        raise ValueError("Wrong GPU")
    a = SimpleNamespace(batch=8, seq=512, depth=16, steps=3000, interval=100)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(six.PairPack, "encode46", six.Six.encode46),
        patch.object(six.Prepare, "only6", six.Six.encode46, create=True),
        patch.object(six.Prepare, "original46", six.Codec.encode46, create=True),
        patch.object(six.Prepare, "encode46", six.Six.prepared),
        patch.object(six.Fused, "_gate_store", six.Six.store),
    ):
        checks = six.verify()
        ids = job.eden_matrix.make_ids(a, job.TOKENS, False)
        for arm in ARMS if seed == 713 else reversed(ARMS):
            dest = root / f"{arm}-{seed}.json"
            if dest.exists():
                check(json.loads(dest.read_text()), seed, arm)
                continue
            r = job.train(a, arm, seed, ids)
            r.update(probe=source(), checks=checks)
            check(r, seed, arm)
            with dest.open("x") as f:
                json.dump(r, f, indent=2, allow_nan=False)


def report(root):
    rows = []
    for seed in (713, 714):
        runs = {}
        for arm in ARMS:
            r = json.loads((root / f"{arm}-{seed}.json").read_text())
            check(r, seed, arm)
            runs["6", arm] = r
            runs["46", arm] = ref(seed, arm)
        for end in range(5, 31):
            for mode, metric in (
                ("native", "loss"),
                ("common", "loss"),
                ("native", "accuracy"),
            ):
                vals = {
                    f"{arm}_{scale}": average(
                        r["records"][end - 4 : end + 1], mode, metric
                    )
                    for (scale, arm), r in runs.items()
                }
                t6 = vals["mx_vod4_6"] - vals["pre_6"]
                t46 = vals["mx_vod4_46"] - vals["pre_46"]
                rows.append(
                    {
                        "seed": seed,
                        "update": end * 100,
                        "metric": mode + "_" + metric,
                        **vals,
                        "tail_6": t6,
                        "tail_46": t46,
                        "interaction": t46 - t6,
                    }
                )
                if end % 10 == 0 and mode == "native" and metric == "loss":
                    print(rows[-1])
    write(root / "interaction.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(713, 714))
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    if a.seed:
        train(a.root, a.seed)
    else:
        report(a.root)
