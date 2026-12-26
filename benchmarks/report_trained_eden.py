"""Validate archived trained decoder measurements and aggregate by training origin."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from . import confirm_trained_inference as confirm
from . import evaluate_trained_eden as ev
from . import fit_trained_situ as situ
from . import profile_trained_eden as timed
from .report_eden_matrix import write


def script(module):
    return sha256(Path(module.__file__).read_bytes()).hexdigest()


def audit(root):
    followup = []
    quality = []
    measurement = []
    startup = []
    by_seed = {}
    for g in range(2):
        cold, base, perf, extra = [
            json.loads((root / f"{k}{g}.json").read_text())
            for k in ("setup", "quality", "timing", "situ")
        ]
        if (
            any(d["source"] != ev.source() for d in (base, perf, extra))
            or perf["script"] != script(timed)
            or extra["script"] != script(situ)
        ):
            raise ValueError("Implementation changed")
        if (
            cold["meta"] != perf["meta"]
            or cold["meta"]["seed"] != 711 + g
            or len(cold["winners"]) != 6
        ):
            raise ValueError("Unmatched baseline or cache")
        if (
            perf["orders"] != list(timed.ORDERS)
            or perf["reverse"] != bool(g)
            or perf["replays"] != timed.REPS
        ):
            raise ValueError("Unexpected benchmark protocol")
        again = json.loads((root / f"confirm{g}.json").read_text())
        if (
            again["meta"] != perf["meta"]
            or again["script"] != script(confirm)
            or again["source"] != ev.source()
            or again["orders"] != perf["orders"]
            or again["reverse"] == perf["reverse"]
            or again["replays"] != timed.REPS
        ):
            raise ValueError("Invalid confirmation settings")
        for n, group in again["captures"].items():
            for m, cap in group.items():
                ref = perf["captures"][n]["nv" if m == "dynamic" else m]
                if cap["hash"] != ref["hash"] or cap.get("compiled_quality") != ref.get(
                    "compiled_quality"
                ):
                    raise ValueError("Changed compiled inference")
        if {(r["tokens"], r["reference"], r["other"]) for r in again["timings"]} != {
            (n, a, b)
            for n in (4096, 512, 128)
            for a, b in (("nv", "dynamic"), ("calibrated", "mx"))
        }:
            raise ValueError("Missing confirmation pair")
        for r in again["timings"]:
            a, b = r["reference"], r["other"]
            expected = [
                b if (v == "B") ^ again["reverse"] else a
                for order in timed.ORDERS
                for v in order
            ]
            if [obs["arm"] for obs in r["samples"]] != expected:
                raise ValueError("Wrong confirmation order")
            factors = []
            for j in range(4):
                base_us, other = [
                    median(
                        v["us"]
                        for v in r["samples"]
                        if v["group"] == j and v["arm"] == k
                    )
                    for k in (a, b)
                ]
                factors.append(other / base_us)
            if factors != r["groups"] or median(factors) != r["speedup"]:
                raise ValueError("Changed confirmation speed")
            followup.append(
                {
                    "gpu": g,
                    "tokens": r["tokens"],
                    "reference": a,
                    "other": b,
                    "speedup": r["speedup"],
                    "slowest_group": min(factors),
                    "best_group": max(factors),
                    **{
                        label + "_" + q: value
                        for label in ("reference", "other")
                        for q, value in r[label + "_us"].items()
                    },
                }
            )
        for origin, doc, check in zip(
            ("base", "mx"), base["runs"], extra["runs"], strict=True
        ):
            if (
                doc["meta"] != check["meta"]
                or doc["meta"]["origin"] != origin
                or doc["meta"]["board"] != cold["meta"]["board"]
                or doc["calibration_hash"] != perf["calibration_hash"]
                or doc["calibration_tokens"] != 32768
            ):
                raise ValueError("Unmatched inputs")
            if origin == "base":
                if (
                    doc["meta"] != cold["meta"]
                    or len(check["compiled_dynamic"]) != 16
                    or not all(i["equal"] for i in check["compiled_dynamic"])
                ):
                    raise ValueError(
                        "Packed readout differs from compiled training path"
                    )
                for k in ("nv", "mx"):
                    for j, entry in enumerate(cold["modes"][k]["calls"]):
                        n = math.prod(entry["shape"])
                        startup.append(
                            {
                                "gpu": g,
                                "mode": k,
                                "tokens": n,
                                "prepare_s": cold["modes"][k]["prepare_s"],
                                "search_call_s": entry["first_s"],
                                "reload_prepare_s": doc["stats"][k]["prepare_s"],
                                "reload_call_s": doc["stats"][k]["reload_s"][j],
                                "compile_call_s": perf["captures"][str(n)][k][
                                    "compile_s"
                                ],
                            }
                        )
            for mode in (*ev.MODES, "mlp", "joint"):
                key = (
                    "calibrated" if mode == "joint" else "nv" if mode == "mlp" else mode
                )
                stats = doc["stats"][key]
                probe = [v for v in doc["probe"] if v["mode"] == key]
                rel = (
                    math.sqrt(
                        sum(r["error"] for r in probe) / sum(r["signal"] for r in probe)
                    )
                    if probe
                    else ""
                )
                value = check["scores"].get(
                    "projections" if mode == "calibrated" else mode
                )
                eager = value["eager"] if value else stats
                comp = value["compiled"] if value else None
                if origin == "base" and mode in ev.MODES:
                    cap = perf["captures"]["4096"][mode]["compiled_quality"]
                    if comp and comp != cap:
                        raise ValueError("Compiled trajectory changed")
                    comp = cap
                for label, r in (("eager", eager), ("compiled", comp)):
                    if r is None:
                        continue
                    if len(r["batches"]) != 16 or any(
                        abs(mean(b[i] for b in r["batches"]) - r[name]) > 2e-7
                        for i, name in enumerate(("loss", "accuracy"))
                    ):
                        raise ValueError("Unmatched validation batches")
                    by_seed[g, origin, label, mode] = r
                    quality.append(
                        {
                            "gpu": g,
                            "seed": 711 + g,
                            "origin": origin,
                            "execution": label,
                            "mode": mode,
                            "loss": r["loss"],
                            "accuracy_pct": 100 * r["accuracy"],
                            "bytes": stats["bytes"],
                            "eager_probe_rel_l2": rel if label == "eager" else "",
                        }
                    )
        if len(perf["timings"]) != 15:
            raise ValueError("Incomplete comparisons")
        for r in perf["timings"]:
            m = r["other"]
            slots = [
                m if (c == "B") ^ bool(g) else "nv"
                for order in timed.ORDERS
                for c in order
            ]
            if slots != [s["arm"] for s in r["samples"]]:
                raise ValueError("Changed order")
            factors = []
            for group in range(4):
                a, b = [
                    median(
                        v["us"]
                        for v in r["samples"]
                        if v["arm"] == arm and v["group"] == group
                    )
                    for arm in ("nv", m)
                ]
                factors.append(b / a)
            if factors != r["groups"] or median(factors) != r["nv_speedup"]:
                raise ValueError("Invalid paired speed")
            measurement.append(
                {
                    "gpu": g,
                    "tokens": r["tokens"],
                    "other": m,
                    **{
                        p + "_" + k: v
                        for p in ("nv", "other")
                        for k, v in r[p + "_us"].items()
                    },
                    "nv_speedup": median(factors),
                    "pooled": r["other_us"]["p50"] / r["nv_us"]["p50"],
                    "min": min(factors),
                    "max": max(factors),
                }
            )
    write(root, "confirm", followup)
    grouped = []
    for origin, label, m in dict.fromkeys(
        (r["origin"], r["execution"], r["mode"]) for r in quality
    ):
        a, b = [[by_seed[g, origin, label, k] for g in range(2)] for k in ("nv", m)]
        delta = [y["loss"] - x["loss"] for x, y in zip(a, b, strict=True)]
        grouped.append(
            {
                "origin": origin,
                "execution": label,
                "mode": m,
                "loss": mean(v["loss"] for v in b),
                "accuracy_pct": 100 * mean(v["accuracy"] for v in b),
                "loss_delta": mean(delta),
                "delta711": delta[0],
                "delta712": delta[1],
                "acc_delta_pp": 100
                * mean(
                    y["accuracy"] - x["accuracy"] for x, y in zip(a, b, strict=True)
                ),
            }
        )
    for name, rows in (
        ("startup", startup),
        ("scores", quality),
        ("means", grouped),
        ("paired", measurement),
    ):
        write(root, name, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.exp.OUT)
    audit(p.parse_args().root)
