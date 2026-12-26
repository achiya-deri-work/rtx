"""Rebuild E36 phase latency, tails and group gates from captured graph timings."""

import argparse
import json
from pathlib import Path

import numpy as np

from rtx.fp8 import MXFP8Problem

from .compare_eden_bank_projections import TRAIN, schedule
from .compare_situ_mx import ORDERS, speed
from .report_eden_matrix import write


def summarize(data):
    if sorted(r["shape"] for r in data["rows"]) != [
        [7680, 768, 768],
        [7680, 768, 2304],
    ]:
        raise ValueError("Missing layer")
    for row in data["rows"]:
        m, k, n = row["shape"]
        problem = MXFP8Problem(m, n, k)
        if row["train"]["pick"] != TRAIN:
            raise ValueError("Different training plan")
        for arm in TRAIN:
            trials = row["trials"][arm]
            if len(trials) != 4:
                raise ValueError("Unequal budget")
            for i, sample in enumerate(trials):
                expected = schedule(arm, i, problem)[1]
                if sample["config"] != json.loads(json.dumps(expected)):
                    raise ValueError("Changed schedule")
                scores = np.asarray(sample["ms"])
                errors = np.asarray(sample["cosine_rel_l2"])
                if (
                    scores.shape != (2, 3)
                    or not np.isfinite(scores).all()
                    or not (scores > 0).all()
                    or errors.shape != (3, 2)
                    or not np.isfinite(errors).all()
                    or not (errors[:, 0] > 0.85).all()
                    or not (errors[:, 1] < 0.6).all()
                ):
                    raise ValueError("Invalid screening results")
            winner = min(
                range(4), key=lambda i: sum(trial[2] for trial in trials[i]["ms"])
            )
            if row["search"]["pick"][arm] != winner:
                raise ValueError("Plan does not minimize joint time")
        for kind in ("train", "search"):
            timing = row[kind]
            groups = timing["groups"]
            if (
                timing["replays_per_sample"] != 12
                or tuple(
                    "".join({"mx": "A", "nv": "B"}[t[0]] for t in g) for g in groups
                )
                != ORDERS
            ):
                raise ValueError("Wrong timing protocol")
            ratios, gain = speed(groups)
            if (ratios, gain) != (timing["ratios"], timing["speedup"]):
                raise ValueError("Inconsistent phase gain")
            for i, (phase, target) in enumerate(
                (("forward", 1.35), ("backward", 1.2), ("joint", None))
            ):
                worst = min(r[i] for r in ratios)
                result = {
                    "layer": "QKV" if n == 2304 else "O",
                    "plan": kind,
                    "phase": phase,
                    "mx": timing["pick"]["mx"],
                    "nv": timing["pick"]["nv"],
                    "speedup": gain[i],
                    "worst_group": worst,
                    "target": target,
                    "passed": None if target is None else worst >= target,
                }
                for arm in TRAIN:
                    samples = np.array(
                        [r[i + 1] for g in groups for r in g if r[0] == arm]
                    )
                    if (
                        not np.isfinite(samples).all()
                        or not (samples > 0).all()
                        or np.median(samples) != timing["ms"][arm][i]
                    ):
                        raise ValueError("Invalid phase timings")
                    for q in (50, 95, 99):
                        result[f"{arm}_p{q}_us"] = 1000 * np.percentile(samples, q)
                yield result


def report(root):
    rows = []
    for gpu in (0, 1):
        data = json.loads((root / f"xproj{gpu}.json").read_text())
        if data["reverse"] != bool(gpu):
            raise ValueError("Wrong capture order")
        rows.extend({"gpu": gpu, **r} for r in summarize(data))
    write(root, "projections", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
