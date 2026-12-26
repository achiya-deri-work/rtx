"""Verify training equality, projection screens and MXFP8 direction measurements."""

import argparse
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import median

from rtx.experimental_situ_moe import SiTUExpertSchedule

from .report_nvfp4_tail import write
from .report_situ_h128_dx import ROOT, load
from .report_situ_h128_front import phase_rows
from .report_situ_h128_scale import hashes
from .report_situ_published_model import audit
from .score_nvfp4_goal import quantile

CONTROL = {64: ROOT / "hdxrepeat64.json", 128: ROOT / "banks/scale/profile/fused.json"}


def verify(run, control):
    audit(run)
    expected = dict(control["nv"], half_panel=True, dx_k128=False, wide_down=False)
    if run.get("half_panel") is not True or run["nv"] != expected:
        raise ValueError("Changed expert schedule")
    for key in control.keys() - {
        "setup",
        "groups",
        "ratios",
        "gain",
        "phase_ms",
        "resident_bytes",
        "search_s",
        "nv",
    }:
        if run[key] != control[key]:
            raise ValueError(f"Changed decoder control or trajectory: {key}")


def summary(run, label):
    row = {
        "case": label,
        "experts": run["experts"],
        "tokens": run["tokens"],
        "gpu": int(run["reverse"]),
    }
    for k, prefix in (("mx", "mx"), ("publish", "nv")):
        ms = [v for g in run["groups"] for v in g[k]]
        for pct in (50, 95, 99):
            row[f"{prefix}_p{pct}_ms"] = quantile(ms, pct / 100)
        row[f"{prefix}_targets_s"] = round(1000 * run["tokens"] / median(ms))
        phases = run["phase_ms"][k]
        for key, values in zip(
            ("fwd", "bwd", "opt"), zip(*phases, strict=True), strict=True
        ):
            row[f"{prefix}_{key}_ms"] = median(values)
        row[f"{prefix}_fb_ms"] = median(f + b for f, b, _ in phases)
        row[f"{prefix}_peak_mib"] = run["setup"][k]["peak_extra_bytes"] / 2**20
    row["fb"] = row["mx_fb_ms"] / row["nv_fb_ms"]
    row["step"] = row["mx_p50_ms"] / row["nv_p50_ms"]
    row["min_group"] = min(run["ratios"])
    row["max_group"] = max(run["ratios"])
    row["remaining_ms"] = row["nv_p50_ms"] - row["mx_p50_ms"] / 1.3
    return row


def screen(root):
    for filename, n, gpu in (("half32", 32768, 64), ("half", 65536, 128)):
        rec = load(root / f"{filename}.json")
        assert (
            rec["shape"] == [128, n // 32, 4, 768, 128]
            and rec["device"] == load(CONTROL[gpu])["device"]
        )
        for k, target, count in (
            ("combine", [False, 4, 16, 128], 7),
            ("dx", [True, 4, 16, 256], 13),
        ):
            entries = rec[k]
            assert len(entries) == count and entries[0]["plan"] == "original"
            for entry in entries:
                assert len(entry["us"]) == 8 and all(
                    isfinite(v) and v > 0 for v in entry["us"]
                )
                assert median(entry["us"]) == entry["median"]
            original = entries[0]["median"]
            selected = next(r for r in entries if r["plan"] == target)["median"]
            yield {
                "tokens": n,
                "phase": k,
                "original_us": original,
                "selected_us": selected,
                "speedup": original / selected,
            }


def report(root):
    models = []
    rows = []
    search = []
    for e, path in CONTROL.items():
        ref = load(path)
        audit(ref)
        if (ref["data"], ref["validation"]) != hashes(ref["tokens"]):
            raise ValueError("Changed token order")
        models.append(summary(ref, "control"))
        trial = load(root / f"final{e}.json")
        verify(trial, ref)
        models.append(summary(trial, "half"))
        component = load(root / f"bank{e}.json")
        assert component["device"] == load(CONTROL[64])["device"]
        assert (
            component["torch"] == trial["torch"] and component["bank"] == trial["bank"]
        )
        assert component["nv"] == asdict(SiTUExpertSchedule(**trial["nv"]))
        assert component["mx_variant"] == trial["mx_variant"]
        assert component["checks"]["control"] == component["checks"]["nv"]
        assert component["seeds"] == [321, 322, 323]
        rows.extend(phase_rows(e, "routed", component))
        trials = [
            json.loads(line)
            for line in (root / f"search{e}.jsonl").read_text().splitlines()
        ]
        assert len(trials) == 8 and len({t["context_id"] for t in trials}) == 1
        for t in trials:
            assert t["family"] == "situ_eden_experts" and t["kernel_revision"] == 29
            assert t["outcome"]["status"] == "ok"
        best = min(trials, key=lambda t: t["outcome"]["median_ms"])
        selected = load(root / f"selected{e}.json")
        assert asdict(SiTUExpertSchedule(**best["config"])) == selected
        assert (
            selected["half_panel"]
            and best["outcome"]["metadata"]["relative_l2"] == [0] * 5
        )
        prior = min(
            t["outcome"]["median_ms"]
            for t in trials
            if not t["config"].get("half_panel")
        )
        current = best["outcome"]["median_ms"]
        search.append(
            {
                "experts": e,
                "trial": trials.index(best) + 1,
                "original_ms": prior,
                "half_ms": current,
                "speedup": prior / current,
            }
        )
    write(root / "screen.csv", list(screen(root)))
    write(root / "steps.csv", models)
    write(root / "directions.csv", rows)
    write(root / "search.csv", search)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
