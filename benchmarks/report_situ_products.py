"""Audit the two D512 overlap screens and registered three-seed runs."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .confirm_dense_pack import plan_bytes, verify
from .report_dense_packets import timings
from .report_e32_stack import write
from .report_e32_traces import graphs
from .report_masked_e128 import verify_pair


def screens(folder):
    labels = {}
    for i in range(2):
        order = ["x-", "w-", "xx", "ww"]
        labels["prodsB", i] = ["mx", "guard", *(order[::-1] if i else order)]
        labels["prodsC", i] = [
            "mx",
            "guard",
            "w-",
            "w-+",
            "ww+",
            "wk+",
            "wp+",
            "k-+",
            "p-+",
        ]
    return list(timings(folder, ("prodsB", "prodsC"), labels, exact=True))


def spans(path):
    for key, _, rows in graphs(path, "guards"):
        assert key in ("overlap", "serial")
        stages = {"down": [], "gate_up": []}
        for i, (_, _, _, name, _, blocks, *_) in enumerate(rows):
            if "DenseJoint" not in name:
                continue
            stage = {6464: "down", 4736: "gate_up"}[blocks]
            start = i + 1 if stage == "down" else i + 2
            a, b = rows[start : start + 2]
            assert sorted((a[5], b[5])) == [80, 170]
            assert all(
                "PingPongGemm" in k[3] or "adjointHidden" in k[3] for k in (a, b)
            )
            assert (a[7] != b[7]) == (key == "overlap")
            span = max(a[2], b[2]) - min(a[1], b[1])
            together = max(0, min(a[2], b[2]) - max(a[1], b[1]))
            stages[stage].append((span / 1000, together / 1000))
        for stage, times in stages.items():
            assert len(times) == 72
            span, together = zip(*times, strict=True)
            yield {
                "arm": key,
                "pair": stage,
                "observations": len(times),
                "mean_span_us": mean(span),
                "mean_overlap_us": mean(together),
                "concurrent": sum(t > 0 for t in together),
            }


def report(folder):
    tuned = json.loads((folder / "searchpar1.json").read_bytes())
    plan = json.loads((folder / "plans.json").read_bytes())["situ"]["nv"]
    print("Search selected the qualified plan:", tuned["winner"] == plan)
    assert tuned["hot_trials"] == 0 and tuned["trials"] == len(tuned["observations"])
    assert any(
        trial["plan"] == tuned["winner"] and trial["status"] == "ok"
        for trial in tuned["observations"]
    )
    for opt in ("adamw", "muon"):
        assert (folder / "plans.json").read_bytes() == plan_bytes(
            512, opt, overlap=True
        )
        for seed in range(741, 744):
            run = json.loads((folder / f"{opt}{seed}.json").read_bytes())
            verify_pair(run, opt, seed, 8192)
            verify(run, seed, 512, opt, overlap=True)
    profile = json.loads((folder / "overtrace1.json").read_bytes())
    assert profile["plans"]["overlap"] == plan
    assert profile["plans"]["serial"] == {
        **plan,
        "down_parallel": "",
        "gu_parallel": "",
    }
    assert profile["scores"]["serial"] == profile["scores"]["overlap"]
    control = json.loads((folder / "prodsB1.json").read_bytes())
    assert all(
        profile["history"][key] == control["history"]["guard"][:24]
        for key in ("serial", "overlap")
    )
    write(folder / "screens.csv", screens(folder))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sqlite", type=Path)
    args = p.parse_args()
    report(args.folder)
    if args.sqlite:
        write(args.folder / "spans.csv", list(spans(args.sqlite)))
