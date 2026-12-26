"""Repeat the D512 MXFP8/NVFP4 complete update with exact token panels."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import compare_d512_adjoint as bench

study = bench.study
frozen = study.frozen


def run(reference, selection, dest):
    if dest.exists():
        raise FileExistsError(dest)
    pair = json.loads(selection.read_text())
    cfg = pair["policy"]
    if (
        pair["identity"]["implementation"] != frozen.digest(Path(bench.layer.__file__))
        or pair["identity"]["source"] != frozen.digest(Path(bench.__file__))
        or pair["identity"]["reference"] != frozen.digest(reference)
        or pair["verified"] != ["ordinary", "fresh", "zeros"]
    ):
        raise ValueError("Changed token panel")
    orig = frozen.deploy

    def deploy(plans):
        if pair["gu_tile"]:
            plans["nv"]["situ"]["gu_dw_tile"] = pair["gu_tile"]
        return orig(plans)

    with (
        TemporaryDirectory() as tmp,
        bench.layer.dispatch(*cfg),
        patch.object(frozen, "deploy", deploy),
    ):
        path = Path(tmp) / "step.json"
        frozen.run(
            reference,
            study.ROOT / "trials" / reference.stem,
            path,
            control=study.ROOT / "model" / reference.name,
        )
        row = json.loads(path.read_text())
    previous = study.ROOT / "lt" / reference.name
    old = json.loads(previous.read_text())
    if (
        row["trials"] != pair["identity"]["trials"]
        or row["tokens"] != old["tokens"]
        or any(
            row["models"][key][k] != old["models"][key][k]
            for key in ("mx", "nv")
            for k in ("init", "rng", "scores", "end")
        )
    ):
        raise ValueError("Prior complete updates differ")
    row["setup"].update(dest=str(dest), token_panel=cfg)
    row.update(
        selection=frozen.digest(selection),
        prior=frozen.digest(previous),
        panel_driver=frozen.digest(Path(__file__)),
    )
    with dest.open("x") as f:
        json.dump(row, f, indent=1, allow_nan=False)
    print("VERIFIED", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    study.perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), study.perf.batch.mixed.experiment():
        run(a.reference, a.selection, a.dest)
