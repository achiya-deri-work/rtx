"""Audit routed weight-grid changes and estimate held-out effects per routing pool."""

import argparse
from math import sqrt
from pathlib import Path

import numpy as np

from . import prefill_e128_row as study
from .report_short_mixed import load, write


def intervals(v):
    # Resample entire routing pools. Windows in one pool share assignments.
    rng = np.random.default_rng(711)
    n = len(v)
    draws = []
    for _ in range(100):
        draws.append(v[rng.integers(n, size=(100, n))].mean(axis=1))
    return np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)


def weights(doc):
    records = doc["weights"]
    assert len(records) == 8
    for w in records:
        assert all(np.isfinite(x) for x in w.values())
        assert 0 < w["minimum"] <= min(w["nv"], w["row"])
        assert w["minimum"] <= w["half"] <= w["nv"] < w["energy"]
        assert 0 <= w["half_fraction"] <= w["minimum_fraction"] <= 1
    result = []
    for i, role in enumerate(("gate", "down")):
        parts = records[i::2]

        def total(k, parts=parts):
            return sum(w[k] for w in parts)

        for mode in ("nv", "row", "minimum", "half"):
            frac = {"nv": 0, "row": 1}.get(mode)
            if frac is None:
                frac = total(mode + "_fraction") / len(parts)
            result.append(
                {
                    "optimizer": doc["meta"]["opt"],
                    "role": role,
                    "mode": mode,
                    "row_fraction": frac,
                    "relative_l2": sqrt(total(mode) / total("energy")),
                    "error_ratio": total(mode) / total("nv"),
                }
            )
    return result


def check(doc, i):
    refs = study.references(i)
    assert doc["meta"] == refs[128]["meta"] and doc["router"] == refs[128]["router"]
    assert doc["observations"] == refs[128]["observations"]
    assert len(doc["plans"]) == 4
    assert set(doc["scores"]) == set(map(str, refs))
    tables = {}
    for b, t in study.base.SHAPES:
        n = str(b * t)
        ref = refs[int(n)]
        src = ref["modes"]["nv"]
        assert doc["bytes"] == src["bytes"]
        for p, q in zip(doc["plans"], src["plans"], strict=True):
            for k in ("routed", "shared", "reuse"):
                assert p[k][n] == q[k][n]
        rows = doc["scores"][n]
        assert set(rows) == set(study.MODES)
        expected = ref["captures"][n]["nv"]
        assert all(rows["nv"][k] == expected[k] for k in ("hash", "loss", "accuracy"))
        assert len({r["hash"] for r in rows.values()}) == len(study.MODES)
        values = np.array([rows[m]["batches"] for m in study.MODES]).transpose(1, 0, 2)
        assert values.shape == (1024 // b, len(study.MODES), 2)
        assert (
            np.isfinite(values).all()
            and np.min(values) >= 0
            and np.max(values[:, :, 1]) <= 1
        )
        counts = values[:, :, 1] * int(n)
        assert np.array_equal(counts, np.rint(counts))
        assert np.allclose(
            values.mean(0),
            [[rows[m]["loss"], rows[m]["accuracy"]] for m in study.MODES],
            rtol=0,
            atol=2e-7,
        )
        tables[int(n)] = values
    return tables


def scores(doc, i):
    result = []
    for n, v in check(doc, i).items():
        delta = (v - v[:, :1]) * [1, 100]
        bounds = intervals(delta)
        for j, m in enumerate(study.MODES):
            loss, pp = delta[:, j].mean(0)
            row = doc["scores"][str(n)][m]
            result.append(
                {
                    "optimizer": doc["meta"]["opt"],
                    "tokens": n,
                    "pools": len(v),
                    "mode": m,
                    "loss": row["loss"],
                    "accuracy": row["accuracy"],
                    "delta_loss": loss,
                    "loss_low": bounds[0, j, 0],
                    "loss_high": bounds[1, j, 0],
                    "delta_pp": pp,
                    "pp_low": bounds[0, j, 1],
                    "pp_high": bounds[1, j, 1],
                }
            )
    return result


def report(root):
    docs = [load(root, f"scores{i}") for i in (0, 1)]
    assert docs[0]["source"] == docs[1]["source"]
    tables = [scores(d, i) for i, d in enumerate(docs)]
    details = [weights(d) for d in docs]
    write(root / "quality.csv", tables[0] + tables[1])
    write(root / "weights.csv", details[0] + details[1])
    for rows in tables:
        for mode in study.MODES[1:]:
            data = [r for r in rows if r["mode"] == mode]
            print(
                data[0]["optimizer"],
                mode,
                "{:.6f} {:.5f}".format(
                    np.mean([r["delta_loss"] for r in data]),
                    np.mean([r["delta_pp"] for r in data]),
                ),
                sum(r["loss_low"] > 0 or r["pp_high"] < 0 for r in data),
                "regressions",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
