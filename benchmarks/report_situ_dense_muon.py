"""Require the same training trajectories before comparing dense Muon schedules."""

import argparse
from pathlib import Path
from statistics import median

from .report_nvfp4_tail import write
from .report_situ_h128_dx import ROOT, load
from .report_situ_h128_half import summary
from .report_situ_h128_scale import hashes
from .report_situ_published_model import audit
from .report_situ_share_dy import verify
from .score_nvfp4_goal import quantile

BASE = ROOT / "rotary_tiles"


def verify_optimizer(pair, precision):
    audit(pair)
    assert pair["control"] == "serial"
    assert pair.keys() == precision.keys()
    for k in pair.keys() - {
        "control",
        "checks",
        "history",
        "ratios",
        "groups",
        "gain",
        "setup",
        "phase_ms",
        "share_dy",
        "resident_bytes",
    }:
        assert pair[k] == precision[k], k
    readers = {k for k in precision["share_dy"] if ".situ_" in k}
    assert set(pair["share_dy"]) == readers
    assert set(pair["share_dy"].values()) in ({4}, {8})
    for arm in ("serial", "publish"):
        assert pair["history"][arm] == precision["history"]["publish"]
        for x, y in zip(pair["checks"], precision["checks"], strict=True):
            assert x["validation"][arm] == y["validation"]["publish"]
    row = {
        "tokens": pair["tokens"],
        "min": min(pair["ratios"]),
        "max": max(pair["ratios"]),
        "median": median(pair["ratios"]),
    }
    for arm in ("serial", "publish"):
        times = [x for g in pair["groups"] for x in g[arm]]
        for q in (50, 95, 99):
            row[f"{arm}_p{q}_ms"] = quantile(times, q / 100)
        row[f"{arm}_opt_ms"] = median(x[-1] for x in pair["phase_ms"][arm])
    return row


def report(root):
    cases = []
    paired = []
    for gpu, k in ((1, 32), (0, 64)):
        old = load(BASE / f"router{k}.json")
        new = load(root / f"update{gpu}.json")
        assert new.keys() - old.keys() == {"group_dense_muon"}
        assert new["group_dense_muon"] is True and new["opt"] == "muon"
        assert new["tokens"] == 1024 * k and new["reverse"] == bool(gpu)
        assert (new["data"], new["validation"]) == hashes(new["tokens"])
        verify(new, old)
        paired.append(verify_optimizer(load(root / f"paired{gpu}serial.json"), new))
        for label, record in (("original", old), ("grouped", new)):
            row = summary(record, label)
            cases.append(row)
            print(
                label,
                k,
                *[
                    round(row[x], 5)
                    for x in (
                        "mx_p50_ms",
                        "nv_p50_ms",
                        "mx_opt_ms",
                        "nv_opt_ms",
                        "step",
                        "min_group",
                        "max_group",
                        "remaining_ms",
                    )
                ],
            )
    write(root / "steps.csv", cases)
    write(root / "optimizer.csv", paired)
    screens = []
    for gpu, name in ((1, "probe1"), (0, "probe0guard")):
        doc = load(root / f"{name}.json")
        live = load(root / f"update{gpu}.json")
        assert doc["device"] == live["device"] and doc["torch"] == live["torch"]
        assert doc["depth"] == 4
        d = 768 if gpu else 1024
        shapes = [[3 * d, d, 64], [d, d, d], [1024, d, 512], [d, 512, d]]
        for group, shape, r in zip(
            ("QKV", "O", "gate_up", "down", "all"),
            [[s] for s in shapes] + [shapes],
            doc["rows"],
            strict=True,
        ):
            assert r["shape"] == shape and r["differences"] == {
                "batched": [],
                "fused": [],
            }
            assert all(len(t) == 8 and min(t) > 0 for t in r["ms"].values())
            m = {key: median(times) for key, times in r["ms"].items()}
            screens.append(
                {
                    "width": d,
                    "group": group,
                    **m,
                    "speedup": m["reference"] / m["fused"],
                }
            )
    write(root / "screen.csv", screens)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=BASE / "dense_muon")
    report(p.parse_args().root)
