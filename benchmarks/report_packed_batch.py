"""Write an offline learning-curve report from four matched 1B training logs."""

import argparse
import csv
import io
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path

LOADS = (512, 1024, 1536, 2048)
COLORS = ("#b05212", "#1363ca", "#8b45bc", "#008372")


def read(root, load):
    path = root / str(load)
    info = json.loads((path / "manifest.json").read_text())
    events = [
        json.loads(s)
        for s in (path / "metrics.jsonl").read_text().splitlines()
        if s.endswith("}")
    ]
    val = [e for e in events if e["event"] == "validation"]
    if len(val) < 2:
        raise FileNotFoundError(f"Waiting for a trained validation at load {load}")
    first = val[0]["time"]
    assert val[0]["step"] == 0 and info["load"] == load
    assert info["batch_tokens"] * 4 == load * 100 and info["split_sequences"] == 0
    # A live writer may be partway through its last record.
    records = (path / "steps.csv").read_text().splitlines(keepends=True)
    steps = list(csv.DictReader(line for line in records if line.endswith("\n")))
    for i, row in enumerate(steps, 1):
        assert int(row["step"]) == i and int(row["tokens"]) == i * info["batch_tokens"]
        assert all(math.isfinite(float(x)) for x in row.values())
    curve = []
    prev = 0
    for event in val:
        step, tokens = event["step"], event["tokens"]
        assert step * info["batch_tokens"] == tokens and step <= len(steps)
        assert step > prev or not curve
        r = {
            "step": step,
            "tokens": tokens,
            "seconds": event["time"] - first,
            "loss": event["val_loss"],
            "accuracy": 100 * event["val_accuracy"],
        }
        if step:
            block = steps[prev:step]
            for col in ("loss", "accuracy", "norm"):
                r["train_" + col] = statistics.mean(float(x[col]) for x in block)
            r["train_accuracy"] *= 100
            r["clipped"] = 100 * sum(float(x["clip"]) < 1 for x in block) / len(block)
            r["speed"] = (
                (tokens - curve[-1]["tokens"])
                / (r["seconds"] - curve[-1]["seconds"])
                / 1000
            )
        curve.append(r)
        prev = step
    times = sorted(float(x["seconds"]) * 1000 for x in steps[1:])

    def percentile(q):
        v = q * (len(times) - 1)
        i = int(v)
        return times[i] + (v - i) * (times[math.ceil(v)] - times[i])

    end = curve[-1]
    complete = end["tokens"] == info["tokens"]
    return info, {
        "load": load,
        "batch": info["batch_tokens"],
        "total": info["steps"],
        "step": len(steps),
        "complete": complete,
        "setup": first - events[0]["time"],
        "run": curve,
        "speed": info["batch_tokens"] / statistics.mean(times),
        "wall": end["tokens"] / end["seconds"] / 1000,
        "timing": [percentile(q) for q in (0.5, 0.95, 0.99)],
        "repairs": int(steps[-1]["repairs"]),
    }


def write(out, filename, data):
    tmp = out / (filename + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out / filename)


def plot(out, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    ink, muted = "#12263b", "#475e74"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6))
    fig.subplots_adjust(
        left=0.068, right=0.975, top=0.79, bottom=0.127, hspace=0.50, wspace=0.145
    )
    fig.text(
        0.036,
        0.945,
        "Learning by elapsed time and data consumed",
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.036,
        0.902,
        "1B masked encoder   /   NVFP4 + packed RMSNorm + MXFP8 attention   /   Muon   /   LR 0.0003",
        color=muted,
        fontsize=11,
    )
    for row, metric in enumerate(("loss", "accuracy")):
        for col, x in enumerate(("seconds", "tokens")):
            ax = axes[row, col]
            for j, (r, c) in enumerate(zip(runs, COLORS, strict=True)):
                points = r["run"]
                ax.plot(
                    [p[x] / (60 if not col else 1e6) for p in points],
                    [p[metric] for p in points],
                    color=c,
                    lw=2,
                    marker=("o", "s", "^", "D")[j],
                    markersize=3.3,
                    label=f"{r['load']:,}",
                )
            ax.set_axisbelow(True)
            ax.grid(True, color="#e0e8ef", linewidth=0.85)
            ax.tick_params(length=0, pad=6)
            ax.set_title(
                "Validation loss   ·   log scale"
                if row == 0
                else "Masked-token accuracy   ·   90–98% detail",
                loc="left",
                pad=12,
                fontsize=12,
                weight="bold",
            )
            ax.set_xlabel(
                "Elapsed minutes" if not col else "Training tokens (millions)",
                labelpad=7,
            )
            ax.set_xlim(0, 14 if not col else 130)
            if not row:
                ax.set_yscale("log")
                ax.set_ylim(0.075, 6.5)
                ax.yaxis.set_major_locator(
                    FixedLocator([0.1, 0.15, 0.25, 0.5, 1, 2, 4, 6])
                )
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.minorticks_off()
            else:
                ax.set_ylim(90, 98)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    fig.text(0.036, 0.85, "Tokens per expert", fontsize=10, weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.156, 0.855),
        ncol=4,
        frameon=False,
        fontsize=11,
        columnspacing=2,
    )
    fig.text(
        0.036,
        0.035,
        "Time starts after initial validation. Later validation and optimizer capture are included. Markers show measured checkpoints.",
        color=muted,
    )
    fig.text(
        0.973,
        0.035,
        f"{sum(r['complete'] for r in runs)}/4 at full budget",
        ha="right",
        weight="bold",
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    plt.close(fig)
    write(out, "learning.png", buf.getvalue())


def build(root, out):
    out.mkdir(parents=True, exist_ok=True)
    metas, runs = zip(*(read(root, n) for n in LOADS), strict=True)
    for key in ("init", "train", "val", "tokens", "targets", "lr", "revision", "arm"):
        assert all(m[key] == metas[0][key] for m in metas), key
    assert len({(r["run"][0]["loss"], r["run"][0]["accuracy"]) for r in runs}) == 1
    boards = {}
    for meta, run in zip(metas, runs, strict=True):
        run["board"] = boards.setdefault(meta["device"], chr(65 + len(boards)))
    lines = io.StringIO()
    fields = [
        "load",
        "step",
        "tokens",
        "seconds",
        "loss",
        "accuracy",
        "train_loss",
        "train_accuracy",
        "train_norm",
        "clipped",
        "speed",
    ]
    w = csv.DictWriter(lines, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in runs:
        w.writerows(dict(p, load=r["load"]) for p in r["run"])
    write(out, "checkpoints.csv", lines.getvalue().encode())
    data = json.dumps(runs, allow_nan=False)
    html = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("__RUNS__", data)
        .replace(
            "__STAMP__", datetime.now().astimezone().strftime("%d %b %Y · %H:%M:%S %Z")
        )
    )
    write(out, "index.html", html.encode())
    plot(out, runs)
    print([(r["load"], r["step"], r["run"][-1]["loss"]) for r in runs], flush=True)
    return all(r["complete"] for r in runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path("docs/packed_1b_results/loads")
    )
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic() + 1800
    while True:
        try:
            if build(args.root, args.out):
                break
        except FileNotFoundError:
            if not args.watch or time.monotonic() >= deadline:
                raise
        if not args.watch or time.monotonic() >= deadline:
            break
        time.sleep(30)
