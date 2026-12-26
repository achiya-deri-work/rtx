"""Pair concurrent down packing with the strongest matched training controls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule

from . import compare_situ_pair_peak as study


def plans(idx):
    shape, base, _ = study.case(idx)
    if idx == 3:
        base = replace(base, overlap_scan="gate_stream", joint_scatter=True)
    elif idx == 5:
        base = replace(base, overlap_scan="joint_stream", joint_scatter=True)
    assert base.joint_scatter and base.weights_first and base.grouped_scales
    mode = (
        "parallel_stream" if base.overlap_scan.endswith("_stream") else "parallel_cta"
    )
    return shape, base, replace(base, overlap_scan=mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--search",
        type=Path,
        help="Measure the tuning winners that differ from both preselected arms",
    )
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    doc = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": args.reverse,
        "rows": [],
    }
    if args.search:
        search = json.loads(args.search.read_text())
        assert all(doc[k] == search[k] for k in ("device", "torch"))
        winners = {r["index"]: r for r in search["rows"]}
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in args.indices:
            shape, base, plan = plans(idx)
            if args.search:
                assert list(shape) == winners[idx]["shape"]
                winner = SiTUExpertSchedule(**winners[idx]["selected"])
                if winner in (base, plan):
                    continue
                plan = winner
            row = study.run(idx, "base", args.reverse, candidate=plan, control=base)
            assert list(shape) == list(row["shape"])
            doc["rows"].append({"index": idx, **row})
            args.out.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    if not doc["rows"]:
        args.out.write_text(json.dumps(doc, indent=2) + "\n")
