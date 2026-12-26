"""Replay retained E32 schedules on the preceding study's ordinary timing draw."""

import argparse
import json
from pathlib import Path

import torch

from .compare_situ_axis_tiles import graphs
from .compare_situ_mx import measure, oracle, screen, speed
from .compare_situ_one_pass import config

MODES = ("x64+pairss+rng", "x64+pairsx+rng")


def trial(idx, reverse):
    names = ["third", "mx", *MODES]
    live, (args, ids, inv, dy) = graphs(idx, names, reverse)
    shape, _, _, row = config(idx)
    for seed in (724, 725, 726):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        ref = oracle(args, ids, inv, dy)
        for tag in names:
            torch.manual_seed(seed)
            screen(live[tag], ref)
        for tag in ("third", *MODES):
            torch.manual_seed(seed)
            f, b, y, grads = live[tag]
            f.replay()
            b.replay()
            if tag == "third":
                expected = torch.cuda.get_rng_state()
                base = (y, *grads)
            else:
                assert torch.equal(expected, torch.cuda.get_rng_state())
                torch.testing.assert_close((y, *grads), base, rtol=0, atol=0)
    for tag in MODES[::-1] if reverse else MODES:
        pairs = {}
        for arm in ("mx", "third") if reverse else ("third", "mx"):
            result = measure({"mx": live[arm], "nv": live[tag]}, ("mx", "nv"), 12)
            ratios, gain = speed(result["groups"])
            pairs[arm] = dict(**result, ratios=ratios, speedup=gain)
            print("pair", idx, tag, arm, gain, flush=True)
        yield {
            "shape": shape,
            "base": row["nv"],
            "mx": row["mx"],
            "reverse": reverse,
            "confirm": tag,
            "timing_seed": 726,
            "pairs": pairs,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    dests = {
        mode: a.dest / f"normal{i}{int(a.reverse)}.json" for i, mode in enumerate(MODES)
    }
    if any(v.exists() for v in dests.values()):
        raise FileExistsError(a.dest)
    rows = {v: [] for v in MODES}
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (5, 0) if a.reverse else (0, 5):
            for record in trial(idx, a.reverse):
                tag = record["confirm"]
                rows[tag].append(record)
                dests[tag].write_text(
                    json.dumps(rows[tag], indent=2, allow_nan=False) + "\n"
                )
