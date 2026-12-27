"""Check the four matched 1B runs and export timing, quality and paired curves."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

N = 2499
T = 51200
RUNS = ("freshfull", "freshsplit", "muonfull", "muonsplit")


def choices(tree):
    if isinstance(tree, dict):
        return {
            k: v if k in ("winner", "selected") else choices(v)
            for k, v in tree.items()
            if k in ("winner", "selected")
            or isinstance(v, dict)
            and k not in ("median_us", "confirmation_us", "rejected")
        }
    return None


def load(folder):
    cfg, stats, signature, panels, plans = (
        json.loads((folder / (key + ".json")).read_text())
        for key in ("experiment", "stats", "signature", "panels", "plans")
    )
    assert cfg["steps"] == N and cfg["tokens_per_step"] == T
    assert len(panels) == 12 and all("half_panel=True" in x for x in panels)
    samples = np.loadtxt(folder / "samples.csv", delimiter=",", skiprows=1)
    assert samples.shape == (N, 9) and np.isfinite(samples).all()
    assert np.array_equal(samples[:, 0], np.arange(1, N + 1)) and not samples[:, -1].any()
    rows = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [*range(75, N, 75), N]
    assert rows[-1]["validation"] == stats["final"]
    assert stats["initial"] == cfg["initial"]
    for r in rows:
        i = r["step"]
        assert np.isfinite(r["validation"]).all()
        assert math.isclose(samples[:i, 1].sum(), r["train_ms"])
        r["warm_train_s"] = float(samples[10:i, 1].sum() / 1000)
    warm = samples[10:]
    wall, fb, opt = warm[:, 1:4].mean(0)
    tail = np.array([r["validation"][:2] for r in rows[-5:]])
    summary = {
        "label": folder.name,
        "wall_ms": wall,
        "fb_ms": fb,
        "optimizer_ms": opt,
        "k_tokens_s": T / wall,
        "p50_ms": np.median(warm[:, 1]),
        "p95_ms": np.percentile(warm[:, 1], 95),
        "p99_ms": np.percentile(warm[:, 1], 99),
        "post_capture_peak_gib": stats["peak"] / 2**30,
        "loss": tail[-1, 0],
        "accuracy": tail[-1, 1],
        "last5_loss": tail[:, 0].mean(),
        "last5_accuracy": tail[:, 1].mean(),
        "last300_train_loss": warm[-300:, 4].mean(),
        "last300_grad_norm": warm[-300:, 6].mean(),
        "clip_count": int((samples[:, 7] < 1).sum()),
        "validation_seconds": sum(r["validation"][2] for r in rows),
        "train_seconds": samples[:, 1].sum() / 1000,
    }
    return {
        "config": cfg,
        "signature": signature,
        "schedule": choices(plans),
        "panels": panels,
        "samples": samples.tolist(),
        "validation": rows,
        "summary": summary,
        "stats": stats,
        "allocator_gib": json.loads((folder / "memory.json").read_text())
        if (folder / "memory.json").exists()
        else None,
    }


def check(a, b):
    x, y = a["config"], b["config"]
    for k in (
        "checkpoint_step",
        "train",
        "val",
        "init",
        "steps",
        "recipe",
        "lr",
        "torch",
        "tokens_per_step",
    ):
        assert x[k] == y[k], k
    assert (x["routed_block"], y["routed_block"]) == (256, 128)
    assert x["gpu"] != y["gpu"]
    assert x["initial"][:2] == y["initial"][:2]
    for k in ("signature", "schedule", "panels"):
        assert a[k] == b[k], k


def curves(data, *, timed=False):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="730" viewBox="0 0 1080 730">',
        '<rect width="100%" height="100%" fill="#fafaf8"/>',
        '<g font-family="system-ui, sans-serif" fill="#182e3b" font-size="15">',
    ]

    def text(x, y, s, attr=""):
        out.append(f'<text x="{x}" y="{y}" {attr}>{s}</text>')

    text(40, 39, "1B encoder  /  Routed-expert Muon", 'font-weight="700" font-size="22"')
    text(750, 37, "●  Full 256", 'fill="#14538c" font-weight="700"')
    text(888, 37, "●  Split 2 × 128", 'fill="#c14918" font-weight="700"')
    for j, (pair, title) in enumerate(
        [("fresh", "From initialization"), ("muon", "From full-Muon step 2,499")]
    ):
        x0 = 90 + j * 530
        text(x0, 88, title, 'font-weight="600" font-size="18"')
        for k, metric in enumerate(["Validation loss", "Accuracy (%)"]):
            y0 = 146 + k * 280
            text(x0, y0 - 21, metric, 'font-weight="600"')
            lines = []
            for arm in ["full", "split"]:
                lines.append(
                    [
                        (
                            r["train_ms"] / 1000 if timed else r["step"],
                            r["validation"][k] * (100 if k else 1),
                        )
                        for r in data[pair + arm]["validation"]
                        if not timed or r["step"] >= 1500
                    ]
                )
            vals = [v for line in lines for i, v in line]
            low, high = min(vals), max(vals)
            span = high - low or 1
            low -= span * 0.045
            high += span * 0.045

            def y(v, origin=y0, lo=low, hi=high):
                return origin + 196 * (hi - v) / (hi - lo)

            for v in np.linspace(low, high, 5):
                out.append(f'<path d="M{x0} {y(v)}h416" stroke="#d8dee1"/>')
                text(x0 - 10, y(v) + 5, f"{v:.2f}" if k else f"{v:.3f}", 'text-anchor="end"')
            if timed:
                start = int(min(line[0][0] for line in lines) // 50) * 50
                end = math.ceil(max(line[-1][0] for line in lines) / 50) * 50
                ticks = range(start, end + 1, 50)
            else:
                start, end = 0, N
                ticks = (0, 500, 1000, 1500, 2000, N)
            for i in ticks:
                text(x0 + (i - start) / (end - start) * 416, y0 + 220, str(i), 'text-anchor="middle"')
            for line, color in zip(lines, ["#14538c", "#c14918"], strict=True):
                points = " ".join(
                    f"{x0 + (i - start) / (end - start) * 416:.2f},{y(v):.2f}" for i, v in line
                )
                out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{points}"/>')
    label = (
        "Measured training seconds through each evaluation   ·   Updates 1,500–2,499"
        if timed
        else "Updates since start of each arm   ·   51,200 tokens/update"
    )
    text(540, 689, label, 'text-anchor="middle"')
    text(
        540,
        714,
        "Boards swapped between pairs. Times include the first update and exclude validation, setup and saves."
        if timed
        else "First evaluation at 75 updates. Each point uses the same held-out set. Scales differ between panels.",
        'text-anchor="middle" font-size="13"',
    )
    return "\n".join([*out, "</g></svg>"])


def momentum(source, dest):
    """Diagnostic on saved FP32 EMA only. The next Nesterov gradient is unavailable."""
    import torch

    from rtx.optim import _orthogonalize

    record = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    assert record["step"] == 2499
    state = record["optimizer"]["state"]

    def l2(z):
        return z.norm(dim=(1, 2))

    def spec(z):
        return torch.linalg.eigvalsh(z @ z.mT)[:, -1].sqrt()

    with gzip.open(dest / "expert_momentum.csv.gz", "wt") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "layer",
                "matrix",
                "expert",
                "rms_ratio",
                "cosine",
                "spectral_ratio_at_matched_rms",
                "alignment_ratio_at_matched_rms",
            ]
        )
        for layer in range(12):
            gu = state[layer * 8 + 4]["momentum_buffer"]
            down = state[layer * 8 + 5]["momentum_buffer"]
            assert gu.shape == (100, 512, 1024) and down.shape == (100, 1024, 256)
            for label, x in zip(["gate", "up", "down"], [*gu.chunk(2, 1), down.mT], strict=True):
                for lo in range(0, 100, 20):
                    v = x[lo : lo + 20].contiguous()
                    a = _orthogonalize(v, False, 5).float()
                    b = _orthogonalize(v.view(-1, 128, 1024), False, 5).view_as(v).float()
                    scale = l2(b) / l2(a)
                    b /= scale[:, None, None]
                    cs = (b * a).sum((1, 2)) / l2(a) ** 2
                    ratio = spec(b) / spec(a)
                    corr = (b * v).sum((1, 2)) / (a * v).sum((1, 2))
                    for j, vals in enumerate(torch.stack([scale, cs, ratio, corr], 1).tolist()):
                        w.writerow([layer, label, lo + j, *vals])


def export(root, dest):
    results = {name: load(root / name) for name in RUNS}
    a, b, c, d = results.values()
    check(a, b)
    check(c, d)
    assert a["config"]["gpu"] == d["config"]["gpu"] and b["config"]["gpu"] == c["config"]["gpu"]
    assert (a["config"]["checkpoint_step"], c["config"]["checkpoint_step"]) == (0, N)
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "evidence.json.gz").write_bytes(
        gzip.compress(json.dumps(results, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    )
    with (dest / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(a["summary"]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(r["summary"] for r in results.values())
    with (dest / "validation.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["arm", "step", "tokens", "loss", "accuracy", "train_s", "warm_train_s", "validation_s"]
        )
        for key, run in results.items():
            for r in run["validation"]:
                loss, acc, sec = r["validation"]
                writer.writerow(
                    [key, r["step"], r["step"] * T, loss, acc, r["train_ms"] / 1000, r["warm_train_s"], sec]
                )
    (dest / "learning.svg").write_text(curves(results))
    (dest / "time.svg").write_text(curves(results, timed=True))
    for k in ("wall_ms", "optimizer_ms", "fb_ms"):
        print(k, mean([r["summary"][k] for r in [a, c]]), mean([r["summary"][k] for r in [b, d]]))
        print("crossover", math.sqrt(a["summary"][k] / b["summary"][k] * c["summary"][k] / d["summary"][k]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, help="Original step-2499 checkpoint for an optional EMA diagnostic"
    )
    args = parser.parse_args()
    export(args.root, args.dest)
    if args.checkpoint:
        momentum(args.checkpoint, args.dest)
