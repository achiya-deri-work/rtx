"""Serve a read-only, loopback-only view of reverse-ablation results."""

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from threading import Lock
from urllib.parse import urlsplit

from .rank_mutations import confirmed, read_passes, rule_key, summarize

TEMPLATE = Path(__file__).with_suffix(".html")


def signature(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def comparison(row, result):
    plan = result["plan"]
    ids = plan["ids"]
    target = ids[row["mask"]]
    names = defaultdict(list)
    simpler = set()
    for mask, cid in enumerate(ids):
        if not cid:
            continue
        parts = [axis for i, (axis, _) in enumerate(plan["edits"]) if mask & (1 << i)]
        names[cid].append(" + ".join(parts) or "Parent")
        if mask.bit_count() < row["component_count"]:
            simpler.add(cid)
    for label, cid in plan.get("extra", {}).items():
        names[cid].append(
            "Tuned winner" if label == "local_winner" else f"Metadata {label}"
        )
    passes = read_passes(result)
    return {
        "runs": [
            {
                "name": " / ".join(labels),
                "target": cid == target,
                "ms": [p[cid] for p in passes],
                "best": [cid == min(simpler, key=p.get) for p in passes],
            }
            for cid, labels in names.items()
        ],
        "case": Path(row["file"]).stem,
        "model": row["model"],
        "seed": row["seed"],
        "method": row["method"],
        "strict": row["strict"],
        "strong": row["strong"],
        "complete": row["complete"],
        "parent": row["parent"],
        "vs_simpler": row["vs_simpler"],
        "vs_local": row["vs_local"],
        "interaction_ms": row["interaction_ms"],
    }


def pack(rows, results):
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[rule_key(r)][signature(r["workload"])].append(r)
    rules = []
    for key, groups in grouped.items():
        shapes = []
        for shape, samples in groups.items():
            runs = [comparison(r, results[r["file"]]) for r in samples]
            passes = all(r["strict"] for r in runs)
            seeds = len({r["seed"] for r in runs})
            status = "confirmed" if confirmed(runs) else "screen" if passes else "miss"

            def ratios(field, runs=runs):
                return [v for r in runs for v in r[field]]

            local = ratios("vs_local")
            simpler = ratios("vs_simpler")
            shapes.append(
                {
                    "workload": json.loads(shape),
                    "seeds": seeds,
                    "status": status,
                    "strong": confirmed(runs, "strong"),
                    "models": sorted({r["model"] for r in runs}),
                    "runs": runs,
                    "floor": min(simpler + local),
                    "simple": median(simpler),
                    "local": median(local) if local else None,
                    "local_floor": min(local) if local else None,
                }
            )
        shapes.sort(
            key=lambda s: (
                not s["strong"],
                s["status"] != "confirmed",
                s["status"] != "screen",
                -s["floor"],
            )
        )
        sample = next(iter(groups.values()))[0]
        rules.append(
            {
                "id": hashlib.sha256(key.encode()).hexdigest()[:16],
                "family": sample["family"],
                "changes": sample["changes"],
                "axes": sorted(dict(sample["edits"])),
                "shapes": shapes,
                "status": shapes[0]["status"],
                "strong": sum(s["strong"] for s in shapes),
                "wins": sum(s["status"] != "miss" for s in shapes),
                "verified": sum(s["status"] == "confirmed" for s in shapes),
                "gpu": results[sample["file"]]["env"]["gpu"],
                "device": sample["gpu"],
                "source": sample["source"][:12],
            }
        )
    return sorted(
        rules,
        key=lambda r: (
            -r["strong"],
            -r["verified"],
            -r["wins"],
            -r["shapes"][0]["floor"],
            r["id"],
        ),
    )


def replay_folders(root):
    return [
        p
        for p in (
            root,
            root / "chains",
            root / "transfer",
            *sorted((root / "waves").glob("*")),
        )
        if (p / "cases.json").is_file()
    ]


def collect(root):
    folders = replay_folders(root)
    if not folders:
        raise ValueError("No replay manifests")
    data = summarize(folders)
    files = {r["file"] for r in data["records"]} | {f for f, _ in data["invalid"]}
    results = {f: json.loads(Path(f).read_text()) for f in files}
    devices = {result["env"]["uuid"] for result in results.values() if "env" in result}
    counts = {}
    for device in devices:
        matched = [
            r for r in results.values() if r.get("env", {}).get("uuid") == device
        ]
        counts[device] = {
            "experiments": len(matched),
            "comparisons": sum(r["gpu"] == device for r in data["records"]),
            "excluded": sum(bool(r.get("invalid")) for r in matched),
        }
    labels = (
        json.loads((root / "devices.json").read_text())
        if (root / "devices.json").exists()
        else {}
    )
    waves = []
    for folder in folders:
        if folder.parent != root / "waves":
            continue
        indexed = {
            Path(f).stem.split("-")[1] for f in files if Path(f).parent == folder
        }
        waves.append(
            {
                "name": folder.name,
                "total": len(json.loads((folder / "cases.json").read_text())),
                "screened": len(indexed),
            }
        )
    latest = max((Path(f).stat().st_mtime for f in files), default=None)
    return {
        "latest": datetime.fromtimestamp(latest, UTC).isoformat() if latest else None,
        "rules": pack(data["records"], results),
        "devices": {k: {"label": labels.get(k, k[:8]), **v} for k, v in counts.items()},
        "waves": waves,
        "threshold": data["threshold"],
        "strong_threshold": data["strong_threshold"],
        "experiments": len(files),
        "comparisons": len(data["records"]),
        "invalid": [[Path(f).stem, reason] for f, reason in data["invalid"]],
    }


class Feed:
    def __init__(self, root):
        self.root = root
        self.lock = Lock()
        self.stamp = None

    def read(self):
        with self.lock:
            stamp = sorted(
                (p, p.stat().st_mtime_ns)
                for base in replay_folders(self.root)
                for p in base.glob("case*.json")
            )
            if self.stamp != stamp:
                self.payload = signature(collect(self.root)).encode()
                self.stamp = stamp
            return self.payload


def handler(feed):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path not in ("/", "/index.html", "/data.json", "/snapshot.html"):
                self.send_error(404)
                return
            is_json = path == "/data.json"
            try:
                if is_json:
                    body = feed.read()
                else:
                    page = TEMPLATE.read_text()
                    if path == "/snapshot.html":
                        payload = feed.read().decode().replace("<", r"\u003c")
                        page = page.replace("/*SNAPSHOT*/null", payload)
                    body = page.encode()
            except (OSError, ValueError, KeyError, TypeError):
                logging.getLogger(__name__).exception("Cannot read replay results")
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header(
                "Content-Type",
                ("application/json" if is_json else "text/html") + "; charset=utf-8",
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args()
    feed = Feed(args.root.resolve())
    feed.read()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(feed)) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
