"""Verify the balanced masked-byte comparisons and rebuild their paired tables."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

from .report_e32_stack import updates
from .report_e32_traces import write

SEEDS = (741, 742, 743)
OPTS = ("adamw", "muon")
ARMS = ("mx", "publish")


def measurements(doc, screen, board, seed, *, sample=False, variant="rms", scope="all"):
    assert doc.get("nv_scope", "all") == scope
    assert doc.get("qk_norm", "rms") == "rms"
    assert doc.get("stabilization", "rms") == variant
    extra = {"rms": 0, "sink": 0, "tanhnorm": 0, "derf": 514, "dyt": 513}
    assert doc["seed"] == seed and doc["opt"] == OPTS[board]
    assert doc["reverse"] == bool((board + seed) % 2)
    assert doc["tokens"] == 8192 and doc["experts"] == 32
    assert doc["control"] == "mx" and doc["inline_phases"]
    expected_router = {
        "flat_row_backend": "warp_cached",
        "qb_backend": "native_warp_fused",
    }
    if sample:
        expected_router = {
            "sinkhorn_tokens": 512,
            "sinkhorn_samples": 16,
            "packed_row_backend": "warp",
            "qb_backend": "native_warp_fused",
            "qb_tokens": 8192,
            "repair_tokens": 8192,
        }
    assert doc["router"] == expected_router
    task = doc["task"]
    assert task["objective"] == "bidirectional_masked_bytes"
    assert task["mask"] == 257 and task["hidden_per_sequence"] == 77
    assert task["sequence"] == 512 and task["targets_per_step"] == 1232
    assert task["validation_targets"] == 19712 and task["validation_seed"] == 19873
    assert task["mask_seed"] == seed + 8000
    row = updates(doc, screen, steps=1500, params=49107212 + 12 * extra[variant])
    row.update(seed=seed)
    for key in ARMS:
        grads = [r[2] for r in doc["history"][key]]
        assert min(grads) > 0
        row[key + "_max_grad"] = max(grads)
        row[key + "_clip_rate"] = mean(v > 1 for v in grads)
    scores = []
    for ck in doc["checks"]:
        assert ck["validation"]["mx"] == ck["common_mx"]["mx"]
        for mode in ("validation", "common_mx"):
            a, b = (ck[mode][k] for k in ARMS)
            assert all(isfinite(l) and l >= 0 and 0 <= acc <= 1 for l, acc in (a, b))
            scores.append(
                {
                    "optimizer": doc["opt"],
                    "seed": seed,
                    "step": ck["step"],
                    "mode": mode,
                    "mx_loss": a[0],
                    "nv_loss": b[0],
                    "delta_loss": b[0] - a[0],
                    "mx_acc": a[1],
                    "nv_acc": b[1],
                    "delta_pp": 100 * (b[1] - a[1]),
                }
            )
    return row, scores


def verify_corpus(path, identities):
    import numpy as np

    from .e32_masked import corrupt

    data = np.load(path, mmap_mode="r")
    assert data.ndim == 1 and len(data) >= 1516 * 8192
    for seed, (_, train_hash, val_hash, _, task) in identities.items():
        for split, raw, mask_seed, digest in (
            ("train_bytes", data[: 1500 * 8192], seed + 8000, train_hash),
            ("validation_bytes", data[-16 * 8192 :], 19873, val_hash),
        ):
            assert sha256(raw).hexdigest() == task[split]
            rows = raw.reshape(-1, 16, 512)
            batches = corrupt(rows, mask_seed)
            assert sha256(batches).hexdigest() == digest
            inputs, labels = batches[:, 0], batches[:, 1]
            hidden = inputs == 257
            assert (hidden.sum(axis=-1) == 77).all()
            assert np.array_equal(labels != -100, hidden)
            assert np.array_equal(np.where(hidden, labels, inputs), rows)


def report(root, screens, corpus=None, *, sample=False):
    timings, scores = [], []
    identities = {}
    for board, opt in enumerate(OPTS):
        raw = screens[board].read_bytes()
        for seed in SEEDS:
            d = json.loads((root / f"mlm{seed}{opt}{board}.json").read_text())
            row, curve = measurements(d, raw, board, seed, sample=sample)
            timings.append(row)
            scores.extend(curve)
            ids = tuple(d[k] for k in ("init", "data", "validation", "torch", "task"))
            assert identities.setdefault(seed, ids) == ids
    for col in (0, 1):
        assert len({v[col] for v in identities.values()}) == len(SEEDS)
    assert len({v[2] for v in identities.values()}) == 1
    for split in ("train_bytes", "validation_bytes"):
        assert len({v[4][split] for v in identities.values()}) == 1
    if corpus is not None:
        verify_corpus(corpus, identities)
    summary = []
    for opt in OPTS:
        subset = [r for r in timings if r["optimizer"] == opt]
        print(
            opt,
            {
                k: round(median(r[k] for r in subset), 4)
                for k in (
                    "paired",
                    "ref_ktps",
                    "nv_ktps",
                    "ref_peak_mib",
                    "nv_peak_mib",
                    "ref_ms_p50",
                    "nv_ms_p50",
                )
            },
        )
        for mode in ("validation", "common_mx"):
            for start in (1128, 1500):
                entry = {"optimizer": opt, "mode": mode, "from_step": start}
                for metric in (
                    "mx_loss",
                    "nv_loss",
                    "delta_loss",
                    "mx_acc",
                    "nv_acc",
                    "delta_pp",
                ):
                    paired = [
                        mean(
                            s[metric]
                            for s in scores
                            if s["optimizer"] == opt
                            and s["mode"] == mode
                            and s["step"] >= start
                            and s["seed"] == seed
                        )
                        for seed in SEEDS
                    ]
                    entry[metric] = mean(paired)
                    if metric in ("delta_loss", "delta_pp"):
                        entry[metric + "_sd"] = stdev(paired)
                summary.append(entry)
                print(
                    mode,
                    start,
                    round(entry["delta_loss"], 5),
                    round(entry["delta_pp"], 3),
                )
    write(root / "updates.csv", timings)
    write(root / "scores.csv", scores)
    write(root / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--screens", type=Path, nargs=2)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    report(
        args.root,
        args.screens
        or (
            args.root / "maskstack0.json",
            args.root.parent / "quant_prep/e32_decoder/stack/stack1.json",
        ),
        args.corpus,
        sample=args.sample,
    )
