"""Build a standalone snapshot of the matrix, following the audited CSVs."""

import argparse
import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from .eden_matrix import MODELS


def snapshot(root):
    def rows(name):
        with (root / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    info = rows("status")
    curves = []
    done = 0
    steps = 0
    for r in info:
        if r["step"] == "":
            continue
        records = json.loads((root.parent / r["file"]).read_text())["records"]
        step = int(r["step"])
        series = []
        elapsed = 0.0
        for x in records:
            if x["step"] > step:
                break
            if x["step"] > 100:
                elapsed += 100 * MODELS[r["model"]].tokens / x["tokens_per_second"]
            series.append(
                {
                    "step": x["step"],
                    "time": elapsed if x["step"] else None,
                    "loss": x["native"]["loss"],
                    "common": x["common"]["loss"],
                    "accuracy": 100 * x["native"]["accuracy"],
                    "grad": x.get("grad_norm_mean"),
                    "clipped": x.get("clipped"),
                    "tps": x.get("tokens_per_second", 0) / 1000 or None,
                    "memory": x.get("peak_allocated", 0) / 2**30 or None,
                }
            )
        curves.append(
            {k: r[k] for k in ("model", "optimizer", "arm", "seed")}
            | {"points": series}
        )
        done += step == 600
        steps += step
    data = {
        "done": done,
        "total": len(info),
        "steps": steps,
        "curves": curves,
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": list(dict.fromkeys(r["model"] for r in info)),
        "summary": rows("summary"),
    }
    page = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace(
            "__DATA__",
            json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
                "<", "\\u003c"
            ),
        )
    )
    tmp = root / "index.tmp"
    tmp.write_text(page)
    tmp.replace(root / "index.html")
    return done, len(info), steps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    last = None
    while True:
        state = snapshot(a.root)
        if state != last:
            print(state, flush=True)
            changed = time.monotonic()
            last = state
        if not a.follow or state[0] == state[1] or time.monotonic() - changed > 1800:
            break
        time.sleep(30)
