"""Compare live JSONL logs. Plotly renders locally. Optional W&B runs stay offline."""

import argparse
import gzip
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

ARMS = ("swiglu", "situ")


def records(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def read(root, arm):
    path = root / arm
    cfg = json.loads((path / "config.json").read_text())
    result = {}
    for name in ("metrics", "gpu"):
        for row in records(path / (name + ".jsonl")):
            result.setdefault(row["step"], {}).update(row)
    return cfg, result


def compare(root):
    data = {arm: read(root, arm) for arm in ARMS}
    ref, rows = data[ARMS[0]]
    alt, other = data[ARMS[1]]
    if {k: v for k, v in ref.items() if k not in ("arm", "device")} != {
        k: v for k, v in alt.items() if k not in ("arm", "device")
    }:
        raise ValueError("Mismatch in paired recipe, parameters, corpus or validation")
    common = sorted(
        s
        for s in rows.keys() & other.keys()
        if "val/bits" in rows[s] and "val/bits" in other[s]
    )
    summary = {"paired_evals": []}
    for s in common:
        if rows[s]["stream"] != other[s]["stream"]:
            raise ValueError(f"Mask stream mismatch at {s}")
        summary["paired_evals"].append(
            {
                "step": s,
                "bytes": s * ref["tokens"],
                "bits_delta": other[s]["val/bits"] - rows[s]["val/bits"],
                "accuracy_delta": other[s]["val/accuracy"] - rows[s]["val/accuracy"],
            }
        )
    for arm, (_, history) in data.items():
        valid = [r for r in history.values() if "val/bits" in r]
        speed = [
            r["speed/tok_s"]
            for r in history.values()
            if r["step"] >= 100 and "speed/tok_s" in r
        ]
        status = "running"
        if (root / arm / "done.json").exists():
            status = "complete"
        elif (root / (arm + ".exit")).exists():
            status = "failed"
        summary[arm] = {
            "step": max(history, default=0),
            "status": status,
            "median_tok_s": statistics.median(speed) if speed else None,
        }
        if valid:
            best = min(valid, key=lambda r: r["val/bits"])
            summary[arm].update(
                best_bits=best["val/bits"],
                best_step=best["step"],
                last_bits=valid[-1]["val/bits"],
                last_accuracy=valid[-1]["val/accuracy"],
            )
    return data, summary


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def sample_gpu(root, data):
    for arm, (cfg, hist) in data.items():
        if not hist or (root / (arm + ".exit")).exists():
            continue
        cmd = [
            "nvidia-smi",
            "-i",
            cfg["device"],
            "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.sm,memory.used",
            "--format=csv,noheader,nounits",
        ]
        try:
            values = list(
                map(
                    float,
                    subprocess.check_output(cmd, text=True, timeout=4)
                    .strip()
                    .split(","),
                )
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        stats = dict(
            zip(
                ("gpu/util", "gpu/temp", "gpu/power", "gpu/mhz", "gpu/mib"),
                values,
                strict=True,
            )
        )
        with (root / arm / "gpu.jsonl").open("a") as f:
            f.write(json.dumps({"step": max(hist), **stats}) + "\n")


def offline(root, data):
    import wandb

    for arm, (cfg, hist) in data.items():
        with wandb.init(
            dir=str(root / arm),
            project="rtx-sparse-mlm",
            mode="offline",
            group=root.name,
            name=arm,
            config=cfg,
            save_code=False,
            settings=wandb.Settings(x_disable_stats=True, disable_git=True),
        ) as run:
            for i, r in sorted(hist.items()):
                metrics = {
                    k: v
                    for k, v in r.items()
                    if isinstance(v, (float, int)) and math.isfinite(v)
                }
                run.log(metrics, step=i)


def render(payload, output, *, refresh=False):
    from plotly.offline import get_plotlyjs

    template = Path(__file__).with_name("sparse_mlm_report.html").read_text()
    html = template.replace("/*PLOTLY*/", get_plotlyjs()).replace(
        "/*PAYLOAD*/", json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    )
    if refresh:
        html = html.replace(
            "<!--REFRESH-->", '<meta http-equiv="refresh" content="30">'
        )
    atomic(output, html)


def report(root, watch, wandb, archive=None):
    while True:
        data, summary = compare(root)
        done = all(summary[a]["status"] != "running" for a in ARMS)
        if watch and not done:
            sample_gpu(root, data)
        atomic(root / "comparison.json", json.dumps(summary, indent=2))
        payload = {
            "summary": summary,
            "series": {a: list(hist.values()) for a, (_, hist) in data.items()},
            "cfg": data["swiglu"][0],
        }
        payload["configs"] = {a: cfg for a, (cfg, _) in data.items()}
        if (root / "holdout.json").exists():
            payload["holdout"] = json.loads((root / "holdout.json").read_text())
        render(payload, root / "index.html", refresh=watch and not done)
        if done or not watch:
            break
        time.sleep(10)
    if archive:
        for arm in ARMS:
            final = json.loads((root / arm / "done.json").read_text())
            if (
                final["steps"] != data[arm][0]["steps"]
                or final["stream"] != data[arm][1][final["steps"]]["stream"]
            ):
                raise ValueError("Incomplete training record")
            payload["summary"][arm]["final"] = final
        archive.write_bytes(
            gzip.compress(json.dumps(payload, allow_nan=False).encode(), mtime=0)
        )
    if wandb:
        offline(root, data)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument(
        "--archive", type=Path, help="Store the completed comparison as JSON.gz"
    )
    p.add_argument(
        "--render",
        type=Path,
        help="Render a JSON.gz archive into this standalone HTML file",
    )
    args = p.parse_args()
    if args.render:
        if args.watch or args.archive or args.wandb:
            p.error("Use --render alone with a JSON.gz input")
        render(json.loads(gzip.decompress(args.root.read_bytes())), args.render)
    else:
        report(args.root.resolve(), args.watch, args.wandb, args.archive)
