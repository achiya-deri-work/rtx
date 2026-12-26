"""Check the independent paired E128 runs and regenerate the evaluation tables."""

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import mean

from . import train_situ_holdout as task
from .report_nvfp4_tail import write
from .report_situ_h128_learning import load, valid
from .report_situ_packed_restart import summary
from .score_nvfp4_goal import quantile

ARMS = ("packed", "baseline")
OPTS = ("adamw", "muon")
TARGETS = task.BATCH * task.LENGTH


@lru_cache(maxsize=3)
def data_hashes(seed):
    return {k: task.digest(x) for k, x in task.arrays(seed).items()}


# The holdout predates the eight-block model. Only offline table reconstruction
# may consume these exact historical source manifests. Live runs require HEAD's
# working files and keep their own versioned tuning context.
HOLDOUT_MANIFEST = "3832f17407d14f1f1b32728dca389507166f35b7e8ef66204e36bde4c0434a00"


def report_sources(saved, digest, live):
    if hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest() == digest:
        return saved
    return live()


def audit(d, opt, seed, verify_data=False, *, archived=False):
    assert (d["opt"], d["seed"]) == (opt, seed) and seed in task.SEEDS
    expected = (
        report_sources(d["sources"], HOLDOUT_MANIFEST, task.sources)
        if archived
        else task.sources()
    )
    assert d["sources"] == expected and d["repairs"] == []
    for name in (
        *task.packed.test.old.train.inline.ROLES,
        "shared_dx",
        "shared_output",
        "mx_dx",
        "mx_output",
    ):
        assert d["counts"][name] >= 4
    ref = load(task.packed.packed.paths(opt, 711)["delayed"])
    assert d["device"] == ref["device"] and d["torch"] == ref["torch"]
    hashes = d["hashes"]
    assert hashes["primary"] == ref["validation"] and d["init"] != ref["init"]
    assert set(hashes) == {"train", *task.SPLITS} and len(set(hashes.values())) == 3
    for digest in (d["init"], *hashes.values()):
        assert len(bytes.fromhex(digest)) == 32
    if verify_data:
        assert hashes == data_hashes(seed)
    assert set(d["history"]) == set(d["setup"]) == set(ARMS)
    for arm in ARMS:
        history = d["history"][arm]
        assert len(history) == task.END
        assert all(
            valid((loss, acc)) and 0 < norm < math.inf for loss, acc, norm in history
        )
        setup = d["setup"][arm]
        assert 0 < setup["seconds"] < math.inf and setup["allocated"] > 0
    for r, step in zip(d["records"], range(100, task.END + 1, 100), strict=True):
        order = ARMS[::-1] if (seed + step // 100) % 2 else ARMS
        assert list(r) == ["step", *order] and r["step"] == step
        late = step in task.LATE
        for arm in ARMS:
            block = r[arm]
            assert block["steps"] == (88 if step == 100 else 100)
            assert block["peak_extra"] >= 0
            assert all(0 < block[k] < math.inf for k in ("gpu_ms", "wall_ms"))
            assert set(block["scores"]) == set(task.SPLITS if late else ("primary",))
            for scores in block["scores"].values():
                views = task.VIEWS if late and arm == "packed" else ("native",)
                assert set(scores) == set(views) and all(map(valid, scores.values()))
                assert len({tuple(pair) for pair in scores.values()}) == len(views)


def evaluations(d):
    for r in d["records"][-len(task.LATE) :]:
        for split in task.SPLITS:
            row = {
                "opt": d["opt"],
                "seed": d["seed"],
                "step": r["step"],
                "split": split,
            }
            scores = {
                "baseline": r["baseline"]["scores"][split]["native"],
                **r["packed"]["scores"][split],
            }
            for key, (loss, accuracy) in scores.items():
                row[key + "_loss"] = loss
                row[key + "_accuracy"] = accuracy
            yield row


def trajectory(d):
    elapsed = dict.fromkeys(ARMS, 0.0)
    for r in d["records"]:
        step = r["step"]
        row = {"opt": d["opt"], "seed": d["seed"], "step": step}
        for key in ARMS:
            block = r[key]
            elapsed[key] += block["steps"] * block["gpu_ms"] / 1000
            val = block["scores"]["primary"]["native"]
            history = d["history"][key][step - 100 : step]
            loss, acc, norm = zip(*history, strict=True)
            metrics = {
                "train_loss": mean(loss),
                "train_accuracy": mean(acc),
                "grad_norm": mean(norm),
                "grad_max": max(norm),
                "clipped": sum(g + 1e-6 > 1 for g in norm),
                "val_loss": val[0],
                "val_accuracy": val[1],
                "gpu_ms": block["gpu_ms"],
                "wall_ms": block["wall_ms"],
                "elapsed_gpu_s": elapsed[key],
                "peak_extra_bytes": block["peak_extra"],
            }
            row.update({f"{key}_{k}": v for k, v in metrics.items()})
        yield row


def timing(d, rows):
    for clock in ("gpu", "wall"):
        row = {
            "opt": d["opt"],
            "seed": d["seed"],
            "clock": clock,
            "windows": len(rows) - 1,
        }
        for key in ARMS:
            ms = [r[f"{key}_{clock}_ms"] for r in rows[1:]]
            row[key + "_mean_ms"] = mean(ms)
            for p in (50, 95, 99):
                row[f"{key}_p{p}_ms"] = quantile(ms, p / 100)
            row[key + "_targets_s"] = 1000 * TARGETS / mean(ms)
            row[key + "_allocated_mib"] = d["setup"][key]["allocated"] / 2**20
            row[key + "_extra_mib"] = (
                max(r[key + "_peak_extra_bytes"] for r in rows[1:]) / 2**20
            )
        row["speedup"] = row["baseline_mean_ms"] / row["packed_mean_ms"]
        yield row


def matched_time(rows):
    """Round up the slower arm to its next observed checkpoint. Never interpolate."""
    for r in rows[-len(task.LATE) :]:
        ref = next(
            x for x in rows if x["baseline_elapsed_gpu_s"] >= r["packed_elapsed_gpu_s"]
        )
        yield {
            "opt": r["opt"],
            "seed": r["seed"],
            "packed_step": r["step"],
            "baseline_step": ref["step"],
            "packed_s": r["packed_elapsed_gpu_s"],
            "baseline_s": ref["baseline_elapsed_gpu_s"],
            "loss_delta": r["packed_val_loss"] - ref["baseline_val_loss"],
            "accuracy_delta_pp": 100
            * (r["packed_val_accuracy"] - ref["baseline_val_accuracy"]),
        }


def report(folder, verify_data=False):
    outputs = {
        k: [] for k in ("summary", "scores", "trajectory", "timing", "matched_time")
    }
    identities = {}
    for opt in OPTS:
        controls = [
            load(task.packed.packed.paths(opt, s)["mx"]) for s in task.control.SEEDS
        ]
        margins = task.control.frozen(controls)
        assert margins == load(task.control.ROOT / opt / "margins.json")
        scores = []
        for seed in task.SEEDS:
            d = load(folder / f"{opt}{seed}.json")
            audit(d, opt, seed, verify_data, archived=True)
            identity = (d["init"], d["hashes"])
            assert identity == identities.setdefault(seed, identity)
            assert all(d["init"] != c["init"] for c in controls)
            scores.extend(evaluations(d))
            rows = list(trajectory(d))
            outputs["trajectory"].extend(rows)
            outputs["timing"].extend(timing(d, rows))
            outputs["matched_time"].extend(matched_time(rows))
        outputs["scores"].extend(scores)
        for split in task.SPLITS:
            selected = [r for r in scores if r["split"] == split]
            for row in summary(
                opt, selected, margins, seeds=task.SEEDS, views=task.VIEWS
            ):
                outputs["summary"].append({"split": split, **row})
    assert len({v[0] for v in identities.values()}) == len(task.SEEDS)
    assert len({v[1]["train"] for v in identities.values()}) == len(task.SEEDS)
    assert len({v[1]["adjacent"] for v in identities.values()}) == 1
    for name, rows in outputs.items():
        write(folder / f"{name}.csv", rows)
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=task.ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for r in report(args.folder, args.verify_data)["summary"]:
        if r["window"] == "end":
            print(
                r["opt"],
                r["split"],
                r["view"],
                r["pass"],
                f"loss upper {r['loss_bound']:+.6f}, accuracy lower {r['accuracy_bound']:+.4f} pp",
            )
