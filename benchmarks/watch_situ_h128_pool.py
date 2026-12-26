"""Refresh local snapshots and audit completed 32K training arms until both jobs exit."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from .report_situ_h128_pool import CORPUS, ROOT, learning, run


def latest(log, readings=None):
    empty = dict.fromkeys(
        (
            "experts",
            "opt",
            "arm",
            "seed",
            "step",
            "kind",
            "refstep",
            "seconds",
            "loss",
            "accuracy",
            "bf16_loss",
        )
    )
    last = empty.copy()
    for line in log.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] == "start":
            _, e, opt, arm, seed = parts
            last = {
                **empty,
                "experts": int(e),
                "opt": opt,
                "arm": arm,
                "seed": int(seed),
                "step": 0,
            }
        if len(parts) == 12 and parts[0] == "eval" and last:
            _, e, opt, seed, arm, kind, ref, n, ms, loss, acc, bf = parts
            if (int(e), opt, int(seed), arm) == (
                last["experts"],
                last["opt"],
                last["seed"],
                last["arm"],
            ):
                last.update(
                    step=int(n),
                    kind=kind,
                    refstep=int(ref),
                    seconds=float(ms),
                    loss=float(loss),
                    accuracy=float(acc),
                    bf16_loss=float(bf),
                )
                if readings is not None and kind == "fixed":
                    readings.append(last.copy())
    status = log.with_suffix(".exit")
    last["state"] = "last observed"
    if status.exists() and status.stat().st_size:
        last["state"] = "complete" if status.read_text().strip() == "0" else "failed"
    return last


def publish(root, tables):
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp)
        learning.save(out, tables)
        for path in sorted(out.iterdir(), key=lambda p: p.name == "curves.js"):
            path.replace(root / path.name)


def watch(logs, root=ROOT, timeout=7200):
    start = time.monotonic()
    while True:
        readings = []
        status = [latest(p, readings) for p in logs]
        done = all(s["state"] in ("complete", "failed") for s in status)
        try:
            tables = run(
                root,
                partial=not done or any(s["state"] == "failed" for s in status),
                corpus=CORPUS,
            )
        except (json.JSONDecodeError, FileNotFoundError):
            if done:
                raise
        else:
            now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
            tables["live"] = [dict(s, snapshot=now) for s in status]
            tables["readings"] = readings
            publish(root, tables)
            print(
                now,
                len(tables["progress"]),
                len(tables["runtime"]) // 2,
                status,
                flush=True,
            )
        if done:
            return
        if time.monotonic() - start > timeout:
            raise TimeoutError("Snapshot job timed out after two hours")
        time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs=2, type=Path)
    watch(p.parse_args().logs)
