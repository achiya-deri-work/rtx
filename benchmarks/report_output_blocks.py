"""Rank selective MXFP8 O input gradients and attribute the full intervention."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from math import comb, isclose
from pathlib import Path
from statistics import mean

from . import report_gradient_window as parent

ROOT = parent.ROOT / "columns" / "blocks"
N = 6
FULL = (1 << N) - 1
MASKS = range(FULL + 1)
STEPS = (64, 100, 150, 160)


def label(mask):
    return "+".join(str(i + 1) for i in range(N) if mask & (1 << i)) or "none"


def values(d, step=None):
    """Loss reductions are positive. Exclude the earliest checkpoint from selection."""

    def loss(r):
        if step is None:
            return mean(v[0] for v in r["scores"][1:])
        return r["scores"][STEPS.index(step)][0]

    scores = {int(m): loss(r) for m, r in d["results"].items()}
    return {m: scores[0] - v for m, v in scores.items()}


def attribution(gain):
    """Exact marginal contributions over all six-factor permutations."""
    result = []
    for i in range(N):
        bit = 1 << i
        terms = [
            (gain[m | bit] - gain[m]) / (N * comb(N - 1, m.bit_count()))
            for m in MASKS
            if not m & bit
        ]
        result.append(sum(terms))
    assert isclose(sum(result), gain[FULL] - gain[0], abs_tol=1e-10)
    return result


def select(gain):
    single, pair = (
        max((m for m in MASKS if m.bit_count() == n), key=gain.__getitem__)
        for n in (1, 2)
    )
    if max(gain[single], gain[pair]) <= 0:
        return 0
    return single if gain[single] >= 0.9 * gain[pair] else pair


def validate(d, opt, seed):
    _, study, raw = parent.load_screen(parent.ROOT, opt, seed)
    assert d["study"] == sha256(raw).hexdigest()
    assert all(d[k] == study[k] for k in ("opt", "seed", "device", "torch", "steps"))
    assert set(d["results"]) == {str(m) for m in MASKS}
    assert d["results"]["0"] == study["results"]["native"]
    assert d["results"][str(FULL)] == study["results"]["out_dx"]
    first = d["results"]["0"]["history"][0][:2]
    for r in d["results"].values():
        parent.finite(r["history"], 148, 3)
        parent.finite(r["scores"], 4)
        assert r["rng"] == d["results"]["0"]["rng"] and r["history"][0][:2] == first
    assert len({tuple(map(tuple, r["history"])) for r in d["results"].values()}) == len(
        MASKS
    )


def load(root, opt):
    docs = []
    hashes = {}
    for seed in parent.ref.SEEDS:
        path = root / f"{opt}{seed}.json"
        data = path.read_bytes()
        d = json.loads(data)
        validate(d, opt, seed)
        if docs:
            assert d["source"] == docs[0]["source"]
        docs.append(d)
        hashes[path.name] = sha256(data).hexdigest()
    return docs, hashes


def aggregate(docs, step=None):
    rows = [values(d, step) for d in docs]
    return {m: mean(row[m] for row in rows) for m in MASKS}


def report(root=ROOT, out=ROOT):
    rankings, details, effects, pairs, choices = [], [], [], [], []
    for opt in parent.ref.LOCKED:
        docs, _ = load(root, opt)
        gain = aggregate(docs)
        final = aggregate(docs, 160)
        chosen = select(gain)
        per_seed = [values(d) for d in docs]
        per_160 = [values(d, 160) for d in docs]
        for m in sorted(MASKS, key=gain.__getitem__, reverse=True):
            rankings.append(
                {
                    "optimizer": opt,
                    "mask": m,
                    "blocks": label(m),
                    "count": m.bit_count(),
                    "selected": int(m == chosen),
                    "mean_loss_reduction": gain[m],
                    "loss_reduction_160": final[m],
                    "wins_160": sum(v[m] > 0 for v in per_160),
                    **{
                        f"gain_{d['seed']}": v[m]
                        for d, v in zip(docs, per_seed, strict=True)
                    },
                }
            )
        for i, d in enumerate(docs):
            hold = select(aggregate(docs[:i] + docs[i + 1 :]))
            choices.append(
                {
                    "optimizer": opt,
                    "held_seed": d["seed"],
                    "blocks": label(hold),
                    "gain": per_seed[i][hold],
                    "gain_160": per_160[i][hold],
                    "all_160": per_160[i][FULL],
                }
            )
            for m in MASKS:
                row = d["results"][str(m)]
                details.append(
                    {
                        "optimizer": opt,
                        "seed": d["seed"],
                        "mask": m,
                        "blocks": label(m),
                        **{
                            f"loss_{t}": r[0]
                            for t, r in zip(STEPS, row["scores"], strict=True)
                        },
                        "accuracy_160": 100 * row["scores"][-1][1],
                        "mean_norm": mean(z[2] for z in row["history"]),
                        "max_norm": max(z[2] for z in row["history"]),
                    }
                )
        share = attribution(gain)
        for i, v in enumerate(share):
            bit = 1 << i
            effects.append(
                {
                    "optimizer": opt,
                    "block": i + 1,
                    "alone": gain[bit],
                    "added_last": gain[FULL] - gain[FULL ^ bit],
                    "attribution": v,
                    "share_pct": 100 * v / gain[FULL],
                    **{
                        f"contribution_{d['seed']}": attribution(x)[i]
                        for d, x in zip(docs, per_seed, strict=True)
                    },
                }
            )
        for i, j in combinations(range(N), 2):
            a, b = 1 << i, 1 << j
            terms = [
                gain[m | a | b] - gain[m | a] - gain[m | b] + gain[m]
                for m in MASKS
                if not m & (a | b)
            ]
            pairs.append(
                {
                    "optimizer": opt,
                    "blocks": label(a | b),
                    "pair_gain": gain[a | b],
                    "interaction_alone": terms[0],
                    "mean_interaction": mean(terms),
                }
            )
    for filename, rows in (
        ("ranking", rankings),
        ("screen", details),
        ("attribution", effects),
        ("pairs", pairs),
        ("leave_one_out", choices),
    ):
        parent.write(out / (filename + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    report(a.root, a.root)
