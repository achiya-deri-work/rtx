"""Validate the E128 QK tile study and summarize the two independent devices."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median

from .report_nvfp4_tail import write
from .report_situ_h128_dx import ROOT, load
from .report_situ_h128_half import summary
from .report_situ_h128_scale import hashes
from .report_situ_published_model import audit
from .report_situ_share_dy import verify


def router_pair(candidate, ref):
    audit(candidate)
    if candidate["router_projection"] != "bf16_fp32":
        raise ValueError("Expected BF16 router projection and FP32 result")
    if candidate.keys() - ref.keys() != {"router_projection"}:
        raise ValueError("Changed the experiment schema")
    for k in ref.keys() - {
        "setup",
        "groups",
        "ratios",
        "gain",
        "phase_ms",
        "resident_bytes",
        "search_s",
        "history",
        "checks",
    }:
        if candidate[k] != ref[k]:
            raise ValueError(f"Changed router control {k}")
    for k in ("mx", "publish"):
        for a, b in zip(ref["checks"], candidate["checks"], strict=True):
            x, y = a["validation"][k], b["validation"][k]
            yield {
                "tokens": ref["tokens"],
                "step": a["step"],
                "arm": k,
                "original_loss": x[0],
                "router_loss": y[0],
                "delta_loss": y[0] - x[0],
                "original_accuracy": x[1],
                "router_accuracy": y[1],
                "delta_pp": (y[1] - x[1]) * 100,
            }


def summarize(root):
    steps, timings, scores = [], [], []
    for gpu, size, name, tiles in [(1, 32, "new32", 2), (0, 64, "new128", 4)]:
        ref = load(ROOT / "share_dy" / f"{name}.json")
        run = load(root / f"tiles{size}.json")
        verify(run, ref)
        if (run["data"], run["validation"]) != hashes(size * 1024) or run[
            "qk_tiles"
        ] != tiles:
            raise ValueError("Changed dataset or tile selection")
        steps.extend((summary(ref, "control"), summary(run, "tiles")))
        candidate = load(root / f"router{size}.json")
        scores.extend(router_pair(candidate, run))
        steps.append(summary(candidate, "bf16_router"))
        live = load(root / f"live{gpu}.json")
        stress = load(root / f"pack{size}.json")
        sweep = load(root / f"sweep{gpu}.json")
        for rec in (live, stress, sweep):
            assert rec["device"] == run["device"] and rec["tokens"] == size * 1024
        assert live["step"] == 268 and len(live["layers"]) == 4
        assert len(sweep["plans"]) == 18 and len(live["plans"]) == 6
        assert [p[:2] for p in stress["plans"]] == live["plans"]
        assert len(stress["us"]) == len(sweep["us"]) == 2
        for source, results in (
            ("training", [layer["us"] for layer in live["layers"]]),
            ("random", stress["us"][:1]),
            ("zeros", stress["us"][1:]),
            ("sweep", sweep["us"][:1]),
            ("sweep_zeros", sweep["us"][1:]),
        ):
            rec = (
                live
                if source == "training"
                else sweep
                if source.startswith("sweep")
                else stress
            )
            for j, plan in enumerate(rec["plans"]):
                times = [row[j] for row in results]
                assert all(
                    len(t) == 12 and all(isfinite(v) and v > 0 for v in t)
                    for t in times
                )
                v, u, s = plan[2:] or [False, 1, 1]
                timings.append(
                    {
                        "tokens": size * 1024,
                        "source": source,
                        "tiles": plan[0],
                        "zero_safe": plan[1],
                        "vector": v,
                        "unroll": u,
                        "stripe": s,
                        "median_us": median(median(t) for t in times),
                        "paired_speed": median(
                            median(row[0]) / median(row[j]) for row in results
                        ),
                    }
                )
    write(root / "validation.csv", scores)
    write(root / "steps.csv", steps)
    write(root / "packing.csv", timings)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
