"""Verify four-arm interleaves and joint E32/E64 timing."""

import argparse
import json
from pathlib import Path

from . import compare_situ_adam_finish as task
from .report_nvfp4_tail import write
from .report_situ_adam_pack import pair_rows


def rows(d, idx, device):
    shape = task.transfer.CASES[idx]
    assert d["shape"] == list(shape) and d["case"] == idx
    assert d["sources"] == task.sources(idx)
    assert d["reverse"] == bool(device) and d["updates"] == 6 and d["sweep_mib"] == 256
    for k in ("separate", "compact", *task.CONTROLS):
        assert (
            d["counts"][k].get("routed", 0)
            == d["counts"][k].get("input_first", 0)
            == int(k != "mx")
        )
        assert len(d["checks"][k]) == 5 and all(
            0.85 < c <= 1.0001 and 0 <= e < 0.6 for c, e in d["checks"][k]
        )
    assert len(d["groups"]) == 4
    for k in task.CONTROLS:
        pairs = []
        for g, seq in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
            if device:
                seq = seq.translate(str.maketrans("AB", "BA"))
            group = d["groups"][g]
            assert [r["key"] for r in group] == list(task.order(g, bool(device)))
            assert (
                "".join(
                    "A" if r["key"] == k else "B"
                    for r in group
                    if r["key"] in (k, "compact")
                )
                == seq
            )
            pairs.append(
                {a: [r["ms"] for r in group if r["key"] == a] for a in (k, "compact")}
            )
        for r in pair_rows(device, k, "compact", pairs):
            yield {
                "experts": shape[0],
                "tokens": shape[0] * shape[1] // shape[2],
                **r,
                "pooled": r["base_p50_us"] / r["writer_p50_us"],
                "minimum": min(r[f"group{i}"] for i in range(1, 5)),
            }


def report(root):
    result = []
    for idx in task.transfer.CASES:
        data = [
            json.loads((root / f"case{idx}gpu{dev}.json").read_text())
            for dev in range(2)
        ]
        assert (
            data[0]["device"] != data[1]["device"]
            and data[0]["torch"] == data[1]["torch"]
        )
        for dev, d in enumerate(data):
            metrics = list(rows(d, idx, dev))
            result.extend(metrics)
            print(
                idx,
                dev,
                [
                    (r["control"], r["phase"], round(r["paired"], 4), r["passing"])
                    for r in metrics
                    if r["phase"] == "total"
                    or (r["control"] == "mx" and r["phase"] in ("forward", "backward"))
                ],
            )
    write(root / "timing.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=task.ROOT)
    report(p.parse_args().folder)
