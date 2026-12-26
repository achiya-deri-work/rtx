"""Audit paired SiTU stage and full-model records against the frozen plans."""

import argparse
import csv
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from . import compare_tail_situ_norm as direct
from . import profile_tail_situ_norm as study
from . import sustain_tail_situ_norm as sustained

perf = study.perf
PRIMARY = ("d512-m8-1.json", "d1024-m32-0.json")
REPEAT = ("d512-m8-0.json", "d1024-m32-1.json")
ROOT = Path("docs/nvfp4_goal/tail/precision/batch/speed")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def paired(timing, labels):
    a, b = labels
    groups = timing["groups"]
    if timing["replays_per_sample"] != 16 or len(groups) != 4:
        raise ValueError("Incomplete timings")
    for group, order in zip(groups, perf.ORDERS, strict=True):
        if [s[0] for s in group] != [a if c == "A" else b for c in order] or not all(
            len(s) == 4 and all(isfinite(t) and t > 0 for t in s[1:]) for s in group
        ):
            raise ValueError("Unexpected group")
    row = {}
    for j, phase in enumerate(("forward", "backward", "joint"), 1):

        def med(group, key, index=j):
            return median(s[index] for s in group if s[0] == key)

        for label in labels:
            value = med([s for g in groups for s in g], label)
            if value != timing["ms"][label][j - 1]:
                raise ValueError("Changed timing median")
            row[label + "_" + phase + "_us"] = value * 1000
        # The requested speed is MXFP8 time / NVFP4 time even on a reverse-order board.
        first, second = ("mx", "nv") if "mx" in labels else labels
        ratios = [med(g, first) / med(g, second) for g in groups]
        row[phase + "_ratio"] = median(ratios)
        row[phase + "_min"] = min(ratios)
    return row


def audit(root):
    folder = root / "situ_norm"
    stages, pairs, steps = [], [], []

    def read(kind):
        data = json.loads((folder / kind / name).read_text())
        if (
            data["control"] != digest(root / name)
            or data["board"] != ref["board"]
            or data["situ_source"] != study.source()
        ):
            raise ValueError((kind, name, "Changed provenance"))
        return data

    long = []
    cases = [(n, False) for n in PRIMARY + REPEAT] + [
        (n, True) for n in ("d1024-a16-0.json", "d1024-m32-1.json")
    ]
    for name, extended in cases:
        ref = study.full.report.read(root / name)
        if name in PRIMARY:
            stage = read("stage")
            for mode, row in stage["models"].items():
                if (
                    not row["exact_separate"]
                    or len(row["rel_l2"]) != 2
                    or any(
                        shape
                        == [
                            ref["setup"]["batch"] * 512,
                            ref["setup"]["layout"]["width"],
                        ]
                        and dtype == "torch.bfloat16"
                        and not alias
                        for shape, dtype, alias in row["saved"]["fused"]
                    )
                ):
                    raise ValueError("Invalid changed-input checks or saved BF16 state")
                worst = max(max(check.values()) for check in row["rel_l2"])
                if not worst <= 0.005:
                    raise ValueError("Unexpected deviation from Inductor")
                stages.append(
                    {
                        "case": name,
                        "mode": mode,
                        "worst_rel_l2": worst,
                        **paired(row["timing"], ("original", "fused")),
                    }
                )
            pair = read("pair")
            if pair["driver"] != digest(Path(direct.__file__)):
                raise ValueError("Different comparison driver")
            pairs.append({"case": name, **paired(pair["timing"], tuple(ref["models"]))})
        result = read("sustained" if extended else "model")
        if name in PRIMARY and result["qkv_reference"] != digest(
            root / "prenorm" / "model" / name
        ):
            raise ValueError("Different QKV control")
        previous = None
        if extended:
            if (
                result["steps"] != perf.WARM + 16 * sustained.sustain.REPS
                or result["reps"] != sustained.sustain.REPS
                or result["driver"] != digest(Path(sustained.sustain.__file__))
                or result["sustained_source"] != digest(Path(sustained.__file__))
            ):
                raise ValueError("Different sustained recipe")
            prior = root / "sustained" / name
            if prior.exists():
                previous = json.loads(prior.read_text())
                if result["prior"] != digest(prior) or any(
                    result[field] != previous[field]
                    for field in (
                        "tokens",
                        "heldout",
                        "board",
                        "steps",
                        "reps",
                        "control",
                    )
                ):
                    raise ValueError("Different sustained control")
        elif any(
            result[field] != ref[field] for field in ("steps", "reps", "tokens")
        ) or result["driver"] != digest(Path(study.full.__file__)):
            raise ValueError("Different step recipe")
        if result["source"] != ref["source"] or result["torch"] != ref["torch"]:
            raise ValueError("Different platform")
        scores = perf.summarize(result["groups"], ref["setup"]["batch"] * 512)
        if scores != result["summary"] or result["setup"]["situ"] != "prenorm":
            raise ValueError("Changed score")
        step = {
            "case": name,
            "seed": ref["setup"]["seed"],
            "speed": scores["speed"],
            "minimum": min(scores["ratios"]),
            "pass": scores["all_pass"],
        }
        for mode, m in result["models"].items():
            old = ref["models"][mode]
            check = m["compiler"]
            if (
                m["init"] != old["init"]
                or (not extended and m["rng"] != old["rng"])
                or (
                    previous is not None and m["rng"] != previous["models"][mode]["rng"]
                )
                or not check["same_rng"]
                or not check["grad_cosine"] > 0.995
                or not check["grad_relative_l2"] < 0.10
                or len(m["scores"]) != result["steps"]
                or not all(isfinite(v) for t in m["scores"] for v in t)
            ):
                raise ValueError("Failed compilation or stream audit")
            for role, r in old["plans"].items():
                if m["plans"][role]["specs"] != [r["specs"][r["index"]]]:
                    raise ValueError("Changed schedule")
            step.update({mode + "_" + k: v for k, v in scores[mode].items()})
            step[mode + "_peak_mib"] = m["peak_mib"]
            step[mode + "_cosine"] = check["grad_cosine"]
            if extended:
                loss, accuracy = m["validation"]
                if not (isfinite(loss) and loss > 0 and 0 <= accuracy <= 1):
                    raise ValueError("Invalid holdout")
                step[mode + "_loss"] = loss
                step[mode + "_accuracy"] = accuracy
        (long if extended else steps).append(step)
    return {"stage": stages, "pair": pairs, "model": steps, "sustained": long}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    root = p.parse_args().root
    with perf.batch.mixed.experiment():
        for label, rows in audit(root).items():
            with (root / "situ_norm" / (label + ".csv")).open("w") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
