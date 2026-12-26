"""Requalify the selected 32K QKV raster on the exact full Muon update."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import check_d512_stripes as check
from . import train_d512_learning as training

audit = training.audit
frozen = training.frozen
perf = training.perf


def verified():
    ref, plans, choice = check.selection()
    transfer = json.loads((check.root / "transfer.json").read_text())
    if (
        transfer["screen"] != check.digest(check.root / "screen.json")
        or transfer["source"] != audit.source(check)
        or transfer["board"]
        != json.loads((check.bench.ROOT.parent / "d512-m16-1.json").read_text())[
            "board"
        ]
        or transfer["checked"] != ["original", "fresh", "zeros"]
    ):
        raise ValueError("Mismatched transfer record")
    result = check.report.verify(transfer["result"], "qkv", 32768, True)
    primary = check.report.verify(
        json.loads((check.root / "screen.json").read_text())["result"],
        "qkv",
        32768,
        False,
    )
    if not all(r["pass_both"] for r in (primary, result)):
        raise ValueError("Both directions must pass on both boards")
    return ref, plans, choice


def run(dest):
    if dest.exists():
        raise FileExistsError(dest)
    ref, _, choice = verified()
    if ref["board"] != perf.job.board():
        raise ValueError("Expected original board")
    path, prior = training.control("d512-m32-0")
    deploy = frozen.deploy

    def install(plans):
        plans["nv"]["qkv"] = choice["plan"]
        return deploy(plans)

    with (
        TemporaryDirectory() as tmp,
        check.search.deploy(choice["width"]),
        patch.object(frozen, "deploy", install),
        audit.rotary.deploy(),
        audit.ordered.embedding.deploy(),
    ):
        out = Path(tmp) / path.name
        audit.ordered.train.run(
            check.bench.ROOT.parent / path.name, audit.panels.root / path.name, out
        )
        row = json.loads(out.read_text())
    expected = prior["frozen"]
    expected["nv"]["qkv"] = choice["plan"]
    if row["frozen"] != expected or any(
        row["models"][mode][k] != prior["models"][mode][k]
        for mode in ("mx", "nv")
        for k in ("scores", "rng", "end", "init")
    ):
        raise ValueError("Changed training trajectory")
    row["setup"].update(
        dest=str(dest), rotary_pack=True, embedding=[1, 32], stripe=choice["width"]
    )
    row.update(
        driver=check.digest(Path(__file__)),
        transfer=check.digest(check.root / "transfer.json"),
        control_graph=check.digest(path),
    )
    with dest.open("x") as f:
        json.dump(row, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.dest)
