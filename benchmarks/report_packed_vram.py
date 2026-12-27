"""Account for compiled graph reservations and allocation lifetimes. Read trusted local traces only."""

import argparse
import csv
import json
import math
import pickle
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

M = 2**20
G = 2**30


def label(d, t, producer=""):
    _, _, shape, kind, *_ = d
    r = tuple(shape)
    if producer == "_scatter_saved_fake" and kind in ("torch.uint8", "torch.float8_e4m3fn"):
        return "Routed X and scales"
    if kind == "torch.bfloat16":
        if r == (4 * t, 512):
            return "Routed gate and up BF16"
        if r == (t, 512):
            return "Shared gate and up BF16"
        if r == (t, 1024):
            return "Residuals and FFN norm outputs"
        # The 75-sequence run saves the 50- and 25-sequence outputs separately.
        if len(r) == 3 and r[1:] == (16, 64) and 0 < r[0] <= t:
            return "Attention output BF16"
        if len(r) and r[0] == t // 512 * 77:
            return "Prediction head"
    if kind == "torch.float32":
        if r == (t * 100 * 10,):
            return "Sinkhorn iteration history"
        if r == (t * 100,):
            return "Sinkhorn input scores"
        if r == (10 * (t + t // 512 * 100),):
            return "Sinkhorn norms and shifts"
        if r in [(t, 100), (t, 64)]:
            return "Router affinity and logits"
        if len(r) == 2 and 16 in r and max(r) >= 12800:
            return "QK norm and softmax statistics"
    if kind in ("torch.uint8", "torch.float8_e4m3fn"):
        if len(r) == 3 and r[1] == 16:
            return "MXFP8 QKV and scales"
        if r[0] == 4 * t:
            return "Routed X and scales" if r[1] in (512, 64) else "Routed SiTU product and scales"
        if r[0] == 1024:
            return "Packed projection inputs"
        if r[0] == t:
            return "Shared X and product with scales"
    if math.prod(r) == 4 * t:
        return "Route assignments and metadata"
    return "Small saves and other"


def tag_owner(path):
    parts = path.split(".")
    return ".".join(parts[:2] if parts[0] in ("state", "inputs", "packed", "delayed") else parts[:1])


def csvfile(path, rows):
    with path.open("w") as h:
        w = csv.DictWriter(h, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def event_trace(d, name, inv, tokens, out):
    with (d / (name + ".pkl")).open("rb") as f:
        snap = pickle.load(f)
    events = [e for e in snap["device_traces"][0] if any(e["pool_id"])]
    (pool,) = {str(e["pool_id"]) for e in events if e["action"] == "alloc"}
    events = [e for e in events if e["action"] in ("alloc", "free_requested", "free_completed")]
    pending = {}
    live = {}
    records = []
    slots = {}
    track = []
    boundary = None
    saves = {x[0]: x for x in inv["saves"]}
    last_fwd = inv["boundary"].get("events")
    held = held_peak = 0
    for i, e in enumerate(events):
        a = e["addr"]
        if e["action"] == "alloc":
            held += e["size"]
            held_peak = max(held_peak, held)
            if (
                name == "training"
                and boundary is None
                and (
                    len(records) == last_fwd
                    if last_fwd
                    else any(f["name"] in ("_make_grads", "_compiled_backward") for f in e["frames"])
                )
            ):
                boundary = i
                for k, x in live.items():
                    if k in saves:
                        assert saves[k][1] <= x["bytes"]
                        x["category"] = label(saves[k], tokens, x["producer"])
                        x["shape"] = "x".join(map(str, saves[k][2]))
                        x["dtype"] = saves[k][3]
                assert sum(x["bytes"] for k, x in live.items() if k not in saves) < M
            assert a not in live
            f = e["frames"][0] if e.get("frames") else {}
            fn = Path(f.get("filename", "")).name
            if fn.startswith("c") and len(fn) > 50:
                fn = "Inductor"
            cur = {
                "slot": slots.setdefault(a, len(slots)),
                "start": i,
                "end": len(events),
                "complete": len(events),
                "bytes": e["size"],
                "category": "",
                "shape": "",
                "dtype": "",
                "producer": e["frames"][1]["name"] if len(e.get("frames", ())) > 1 else "",
                "source": fn,
                "line": f.get("line", 0),
                "function": f.get("name", ""),
            }
            live[a] = cur
            records.append(cur)
            track.append((i, cur, 1))
        elif e["action"] == "free_requested":
            cur = live.pop(a)
            cur["end"] = i
            track.append((i, cur, -1))
        else:
            held -= pending[a]["bytes"]
            pending[a]["complete"] = i
            del pending[a]
        if e["action"] == "free_requested":
            pending[a] = cur
    # Cross-stream input packs can still be marked active_pending_free at
    # snapshot time. Bound the peak both with and without these reservations.
    assert set(pending) == {
        b["address"]
        for s in snap["segments"]
        if str(s["segment_pool_id"]) == pool
        for b in s["blocks"]
        if b["state"] == "active_pending_free"
    }
    for a, r in live.items():
        r["category"] = (
            "Gradient storage"
            if str(a) in inv["owners"] and inv["owners"][str(a)][0][0].startswith("grad.")
            else "Other persistent"
        )
    for r in records:
        if not r["category"]:
            r["category"] = "Temporary"
    count = Counter()
    timeline = []
    total = 0
    groups = sorted({r["category"] for r in records})
    for i, r, sign in track:
        count[r["category"]] += sign * r["bytes"]
        total += sign * r["bytes"]
        timeline.append(dict(event=i, live=total, **{k: count[k] for k in groups}))
    peak = max(timeline, key=lambda r: r["live"])
    result = {
        "pool": pool,
        "allocations": len(records),
        "addresses": len(slots),
        "bytes_requested": sum(r["bytes"] for r in records),
        "peak": peak["live"],
        "peak_event": peak["event"],
        "end": total,
        "held_peak": held_peak,
        "pending_at_snapshot": held - total,
        "pending_blocks": len(pending),
    }
    if name == "training":
        assert boundary
        result["boundary"] = boundary
        result["forward_peak"] = max(r["live"] for r in timeline if r["event"] < boundary)
        result["forward_end"] = next(r["live"] for r in reversed(timeline) if r["event"] < boundary)
        created = [r for r in records if r["start"] < boundary <= r["end"] and r["category"] != "Temporary"]
        result["saved"] = sum(r["bytes"] for r in created)
        result["new_storages"] = len(created)
        result["logical_saved"] = sum(
            math.prod(x[2])
            * {
                "bfloat16": 2,
                "float32": 4,
                "float8_e4m3fn": 1,
                "uint8": 1,
                "int64": 8,
                "int32": 4,
                "bool": 1,
                "float16": 2,
            }[x[3].split(".")[-1]]
            for x in inv["saves"]
        )
        result["referenced"] = sum(x[1] for x in saves.values())
        result["saves"] = len(inv["saves"])
        result["unique"] = len(saves)
        rows = []
        for g in groups:
            act = [r for r in created if r["category"] == g]
            if not act:
                continue
            retained = sum(r["bytes"] for r in act)
            rows.append(
                {
                    "group": g,
                    "storages": len(act),
                    "retained_MiB": retained / M,
                    "at_peak_MiB": peak[g] / M,
                    "ideal_reduction_MiB": (peak["live"] - max(r["live"] - r[g] for r in timeline)) / M,
                }
            )
        rows.sort(key=lambda r: -r["retained_MiB"])
        # This benchmark has 12 layers with BF16 16x64 attention outputs.
        assert (
            sum(
                peak_bytes["retained_MiB"]
                for peak_bytes in rows
                if peak_bytes["group"] == "Attention output BF16"
            )
            == 12 * tokens * 1024 * 2 / M
        )
        csvfile(out / "saves.csv", rows)
        csvfile(out / "timeline.csv", timeline)
        result["peak_parts"] = {k: v for k, v in peak.items()}
        result["peak_site"] = next(r for r in records if r["start"] == peak["event"])
    csvfile(out / (name + "_allocations.csv"), records)
    return result


def inventory(d, inv, out):
    snap = pickle.loads((d / "optimizer.pkl").read_bytes())
    groups = Counter()
    owners = []
    for seg in snap["segments"]:
        for b in seg["blocks"]:
            if b["state"] != "active_allocated":
                continue
            matches = inv["owners"].get(str(b["address"]), [])
            name, _, shape, dtype, *_ = matches[0] if matches else ("unattributed", 0, [], "")
            groups[tag_owner(name)] += b["size"]
            owners.append(
                {
                    "name": name,
                    "shape": "x".join(map(str, shape)),
                    "dtype": dtype,
                    "bytes": b["size"],
                    "aliases": len(matches),
                    "pool": str(seg["segment_pool_id"]),
                }
            )
    csvfile(out / "owners.csv", owners)
    return groups


def export(root, dest, runs):
    dest.mkdir(exist_ok=True, parents=True)
    summary = []
    ledger = []
    stages = []
    persistent = []
    saves = []
    graph = []
    checks = []
    details = {}
    chart = []
    with (
        zipfile.ZipFile(dest / "allocations.zip", "w", zipfile.ZIP_DEFLATED) as z,
        tempfile.TemporaryDirectory() as td,
    ):
        for key, load in runs.items():
            d = root / key
            out = Path(td) / key
            out.mkdir()
            inv = json.loads((d / "inventory.json").read_text())
            phases = {a["name"]: a for a in json.loads((d / "phases.json").read_text())}
            end = phases["replay_end"]
            released = phases["unused_cache_released"]
            pools = end["pools"]
            for p in phases.values():
                stages.append(
                    {
                        "run": key,
                        "phase": p["name"],
                        "used_MiB": (p["total"] - p["free"]) / M,
                        "free_MiB": p["free"] / M,
                        "allocated_MiB": p["allocated_bytes.all.current"] / M,
                        "interval_allocated_peak_MiB": p["allocated_bytes.all.peak"] / M,
                        "reserved_MiB": p["reserved_bytes.all.current"] / M,
                        "interval_reserved_peak_MiB": p["reserved_bytes.all.peak"] / M,
                        "retries": p["num_alloc_retries"],
                        "ooms": p["num_ooms"],
                        "pools": len(p["pools"]),
                    }
                )
            captures = {
                name: event_trace(d, name, inv, load * 25, out)
                for name in ["training", "validation", "optimizer"]
            }
            details[key] = captures
            tags = {"(0, 0)": "ordinary"}
            for name, v in captures.items():
                tags[v["pool"]] = name
                graph.append(
                    {
                        "run": key,
                        "graph": name,
                        "reserved_MiB": pools[v["pool"]]["total"] / M,
                        "peak_MiB": v["peak"] / M,
                        "at_exit_MiB": v["end"] / M,
                        "allocated_sum_MiB": v["bytes_requested"] / M,
                        "allocations": v["allocations"],
                        "distinct_start_addresses": v["addresses"],
                    }
                )
            for pool in phases["before_training"]["pools"]:
                if pool != "(0, 0)":
                    tags[pool] = "train_route"
            for pool in (
                phases["before_validation"]["pools"].keys() - phases["after_training"]["pools"].keys()
            ):
                tags[pool] = "val_route"
            if "routes" in inv:
                assert {
                    str(tuple(r[k])) for r in inv["routes"] for k in ("init", "late", "early") if r[k]
                } == {p for p, t in tags.items() if t.endswith("route")}
            assert set(tags) == set(pools)
            amounts = Counter()
            for pool, tag in tags.items():
                amounts[tag] += pools[pool]["total"]
            reserved = sum(amounts.values())
            assert reserved == end["reserved_bytes.all.current"]
            used = end["total"] - end["free"]
            ledger.append(
                dict(
                    run=key,
                    **{
                        k + "_MiB": amounts[k] / M
                        for k in [
                            "ordinary",
                            "training",
                            "train_route",
                            "val_route",
                            "validation",
                            "optimizer",
                        ]
                    },
                    outside_allocator_MiB=(used - reserved) / M,
                    free_MiB=end["free"] / M,
                    capacity_MiB=end["total"] / M,
                )
            )
            csvfile(out / "pools.csv", [dict(pool=p, owner=tags[p], **q) for p, q in pools.items()])
            owners = inventory(d, inv, out)
            assert sum(owners.values()) == phases["after_optimizer"]["allocated_bytes.all.current"]
            for group, b in owners.most_common():
                persistent.append({"run": key, "group": group, "allocated_MiB": b / M})
            with (out / "saves.csv").open() as f:
                saves.extend(dict(run=key, **s) for s in csv.DictReader(f))
            for file in out.iterdir():
                z.write(file, key + "/" + file.name)
            for filename in ("signature.json", "samples.csv", "panels.json"):
                if (d / filename).exists():
                    z.write(d / filename, key + "/" + filename)
            tr = captures["training"]
            with (out / "timeline.csv").open() as f:
                series = []
                for row in csv.DictReader(f):
                    event = int(row["event"])
                    live = int(row["live"])
                    scratch = int(row["Temporary"])
                    grad = int(row["Gradient storage"])
                    series.append(
                        [event, *(round(b / M, 2) for b in (live - scratch - grad, grad, scratch))]
                    )
            chart.append(
                {
                    "name": key,
                    "load": load,
                    "ledger": ledger[-1],
                    "timeline": series,
                    "boundary": tr["boundary"],
                    "peak": tr["peak_event"],
                    "saves": [s for s in saves if s["run"] == key],
                }
            )
            summary.append(
                {
                    "run": key,
                    "tokens_per_expert": load,
                    "tokens": load * 25,
                    "used_GiB": used / G,
                    "free_GiB": end["free"] / G,
                    "reserved_GiB": reserved / G,
                    "live_GiB": end["allocated_bytes.all.current"] / G,
                    "saved_GiB": tr["saved"] / G,
                    "training_high_water_GiB": tr["peak"] / G,
                    "training_pool_GiB": amounts["training"] / G,
                    "routing_pools_GiB": (amounts["train_route"] + amounts["val_route"]) / G,
                    "released_MiB": (released["free"] - end["free"]) / M,
                    "peak_setup_allocated_GiB": max(p["allocated_bytes.all.peak"] for p in phases.values())
                    / G,
                }
            )
            if (d / "route_checks.json").exists():
                checks.extend(dict(run=key, **r) for r in json.loads((d / "route_checks.json").read_text()))
    for name, rows in {
        "scaling": summary,
        "ledger": ledger,
        "phases": stages,
        "persistent": persistent,
        "saves": saves,
        "graphs": graph,
        "route_checks": checks,
    }.items():
        if rows:
            csvfile(dest / (name + ".csv"), rows)
    (dest / "captures.json").write_text(json.dumps(details, indent=2) + "\n")
    template = Path(__file__).with_name("packed_vram.html").read_text()
    (dest / "index.html").write_text(
        template.replace("__DATA__", json.dumps(chart, separators=(",", ":")).replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local directories with trusted capture pickles")
    parser.add_argument("dest", type=Path)
    parser.add_argument("runs", nargs="+", help="Directory name and tokens/expert, e.g. ram2048=2048")
    args = parser.parse_args()
    export(args.root, args.dest, {k: int(v) for k, v in (s.split("=") for s in args.runs)})
