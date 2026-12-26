"""Verify H128 Muon trajectories, independent screens and timing groups."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .report_situ_published_model import audit
from .score_nvfp4_goal import quantile

ROOT = Path("docs/nvfp4_goal/published_grid/model/muon")


def records(root, reference):
    for e, gpu in [(64, 1), (128, 0)]:
        base = json.loads((reference / f"pum{e}muonmx{gpu}.json").read_text())
        audit(base)
        screen = json.loads((root / f"h128probe{gpu}.json").read_text())
        for ctrl in ("batched", "mx"):
            path = root / f"hmuon{e}{ctrl}.json"
            d = json.loads(path.read_text())
            audit(d)
            for k in (
                "seed",
                "data",
                "validation",
                "init",
                "device",
                "torch",
                "params",
                "tokens",
                "depth",
                "steps",
                "experts",
                "reverse",
                "opt",
            ):
                assert d[k] == base[k], (k, path)
            assert d["control"] == ctrl and d["router"] == "wide"
            assert d["experts"] == e and d["opt"] == "muon"
            for side in ("gate_up", "down"):
                study = screen[side]
                assert d["schedule"] == study["schedules"]["g32"]
                assert all(len(v) == 8 and min(v) > 0 for v in study["ms"].values())
            for key in [ctrl, "publish"]:
                prior = "mx" if key == "mx" else "publish"
                assert d["history"][key] == base["history"][prior]
                assert all(
                    x["validation"][key] == y["validation"][prior]
                    for x, y in zip(d["checks"], base["checks"], strict=True)
                )
                times = [v for g in d["groups"] for v in g[key]]
                f, b, u = [median(v) for v in zip(*d["phase_ms"][key], strict=True)]
                loss, acc = d["checks"][-1]["validation"][key]
                yield {
                    "file": path.name,
                    "experts": e,
                    "arm": key,
                    "gain": d["gain"],
                    "min_group": min(d["ratios"]),
                    "max_group": max(d["ratios"]),
                    "n": len(times),
                    "p50_ms": median(times),
                    "p95_ms": quantile(times, 0.95),
                    "p99_ms": quantile(times, 0.99),
                    "tokens_s": round(d["tokens"] * 1000 / median(times)),
                    "resident_mib": d["resident_bytes"][key] / 2**20,
                    "forward_ms": f,
                    "backward_ms": b,
                    "clip_update_ms": u,
                    "final_loss": loss,
                    "final_accuracy": acc,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT.parent)
    a = parser.parse_args()
    data = list(records(a.root, a.reference))
    with (a.root / "timings.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
