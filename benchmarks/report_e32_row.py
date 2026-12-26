"""Check all six E32 controls, including original route membership and batch scores."""

import argparse
from pathlib import Path

import numpy as np

from . import prefill_e32_row as job
from .report_short_mixed import load, write


def check(raw, i, opt, seed):
    ref = job.archive(opt, seed)
    assert raw["meta"] == ref["meta"] and raw["observations"] == ref["observations"]
    assert raw["plans"] == job.plans(i)
    assert raw["scores"]["nv"] == ref["scores"]["nv"]
    assert set(raw["scores"]) == set(job.study.MODES)
    assert len(raw["weights"]) == 12
    for w in raw["weights"]:
        assert 0 < w["minimum"] <= min(w["nv"], w["row"])
        assert w["minimum"] <= w["half"] <= w["nv"] < w["energy"]
    assert raw["scores"]["nv"]["expert_overlap"] == [1.0] * 6
    rows = []
    for mode in job.study.MODES:
        r = raw["scores"][mode]
        v = np.asarray(r["batches"])
        assert v.shape == (16, 2) and np.isfinite(v).all()
        assert np.all(v >= 0) and np.all(v[:, 1] <= 1)
        assert np.array_equal(v[:, 1] * 8192, np.rint(v[:, 1] * 8192))
        assert np.allclose(v.mean(0), [r["loss"], r["accuracy"]], atol=2e-7, rtol=0)
        overlap = np.asarray(r["expert_overlap"])
        assert (
            overlap.shape == (6,)
            and overlap[0] == 1
            and np.all((overlap >= 0) & (overlap <= 1))
        )
        rows.append(
            {
                "optimizer": opt,
                "seed": seed,
                "mode": mode,
                "loss": r["loss"],
                "accuracy": r["accuracy"],
                "delta_loss": r["loss"] - raw["scores"]["nv"]["loss"],
                "delta_pp": 100 * (r["accuracy"] - raw["scores"]["nv"]["accuracy"]),
                "final_overlap": overlap[-1],
                "mean_after_first": overlap[1:].mean(),
            }
        )
    return rows


def report(root):
    rows = []
    signatures = set()
    for i in (0, 1):
        for name, opt, seed in job.saved.cases(i):
            if name == "moe82":
                raw = load(root, f"row-{opt}-{seed}")
                signatures.add((raw["source"], raw["bytes"]))
                rows.extend(check(raw, i, opt, seed))
    assert len(signatures) == 1 and len(rows) == 36
    write(root / "transfer.csv", rows)
    for opt in job.saved.OPTS:
        for mode in job.study.MODES[1:]:
            sel = [r for r in rows if r["mode"] == mode and r["optimizer"] == opt]
            assert sorted(r["seed"] for r in sel) == list(job.saved.SEEDS)
            print(
                opt,
                mode,
                *(
                    round(np.mean([r[k] for r in sel]), 7)
                    for k in ("delta_loss", "delta_pp", "final_overlap")
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
