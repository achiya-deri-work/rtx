"""Blind replays on new inputs for the two search policies and their shortlists."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from rtx.experimental_direct_projection import direct_projection

from .compare_eden_pack import validate
from .compare_projection_retention import compare
from .compare_situ_mx import capture


def choice(doc, count):
    return min(
        (r for r in doc["trials"][:count] if r["eligible"]), key=lambda r: r["us"]
    )["fwd"]


def run(root, reverse):
    result = []
    for m in (8192, 5120) if reverse else (5120, 8192):
        old, new = [
            json.loads((root / f"region{m}{arm}0.json").read_text())
            for arm in ("old", "new")
        ]
        assert old["gpu"] == new["gpu"] and old["rows"] == new["rows"] == m
        assert old["previous"] and not new["previous"]
        assert old["seconds"] == new["seconds"]
        selections = {
            "old": old["winner"],
            "new": new["winner"],
            "old8": choice(old, 8),
            "new8": choice(new, 8),
        }
        torch.manual_seed(917)
        x, w, dy = [
            torch.randn(n, 512, device="cuda").mul_(s).bfloat16()
            for n, s in ((m, 1.0), (512, 0.02), (m, 0.01))
        ]
        args = x.requires_grad_(), w.requires_grad_()
        bw = {
            "dw": "64x64" if m == 5120 else "64x128",
            "dx": "coop_3" if m == 5120 else "plain",
            "parallel": "dw_first",
        }
        graphs = {}
        for fwd in list(dict.fromkeys(selections.values()))[:: -1 if reverse else 1]:
            torch.compiler.reset()
            graphs[fwd] = capture(partial(direct_projection, fwd=fwd, **bw), args, dy)
        pairs = {}
        for label, fwd in selections.items():
            if fwd == selections["new"] or fwd in pairs:
                continue
            a, b = graphs[fwd], graphs[selections["new"]]
            seeds = validate(a, b, x, w, dy)
            print(m, label, flush=True)
            pairs[fwd] = {"seeds": seeds, "timing": compare(a, b, reverse)}
        result.append(
            {"rows": m, "selections": selections, "backward": bw, "pairs": pairs}
        )
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "reverse": reverse,
        "rows": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = run(a.root, a.reverse)
    a.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
