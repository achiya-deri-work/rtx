"""Summarize local gate errors with equal weight per seed, step and layer."""

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = (
    Path(__file__).resolve().parents[1]
    / "docs/nvfp4_goal/tail/precision/step_loss/gate"
)
METRICS = ("error", "gain", "norm_ratio")
OPERANDS = ("x", "w", "gate", "up", "z", "packed", "dd", "packed_dd")
BLOCKS = (1, 5, 11, 16)


def aggregate():
    rows = defaultdict(dict)
    for parent, shard in itertools.product((ROOT, ROOT / "gain"), (0, 1)):
        with (parent / f"operands{shard}.csv").open() as f:
            for row in csv.DictReader(f):
                idx = tuple(int(row[k]) for k in ("seed", "step", "block"))
                key = (row["case"], row["operand"])
                values = {k: float(row[k]) for k in METRICS}
                if idx in rows[key] or not all(map(math.isfinite, values.values())):
                    raise ValueError((idx, key))
                rows[key][idx] = values
    cases = {c for c, _ in rows}
    expected = set(itertools.product(range(713, 717), (500, 1500, 2800), BLOCKS))
    if len(cases) != 15 or set(rows) != set(itertools.product(cases, OPERANDS)):
        raise ValueError("Missing case or operand")
    for (case, operand), data in sorted(rows.items()):
        if data.keys() != expected:
            raise ValueError((case, operand))
        for b in ("all", *BLOCKS):
            group = [v for (_, _, block), v in data.items() if b in ("all", block)]
            yield dict(
                case=case,
                operand=operand,
                block=b,
                count=len(group),
                **{k: mean(v[k] for v in group) for k in METRICS},
            )


if __name__ == "__main__":
    results = list(aggregate())
    with (ROOT / "operands.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        out.writeheader()
        out.writerows(results)
