"""Attribute the 303M sequence training graphs, including overlapping Muon streams."""

import argparse
import csv
import gzip
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

from benchmarks.sparse_stack_report import backend, read_ncu


def model_ops(rows):
    names = [r["name"] for r in rows]

    def indices(substr):
        return [i for i, s in enumerate(names) if substr in s]

    def tag(start, stop, component, op):
        for i in range(start, stop):
            assert "op" not in rows[i], i
            rows[i].update(phase=phase, component=component, op=op, layer=layer)

    def series(start, component, entries):
        for i, (key, op) in enumerate(entries, start):
            if key not in names[i]:
                raise ValueError(f"Expected {key} at {i}, got {names[i][:80]}")
            tag(i, i + 1, component, op)

    phase, layer = "Forward", None
    att, exp, norm, head = "Attention", "Experts", "Residual and RMSNorm", "LM head"
    anchors = [indices(s) for s in ("Forwardhk", "FinalizeAssignments", "Gathertokens")]
    assert all(len(x) == 8 for x in anchors)
    tag(0, 1, norm, "Embedding and RMSNorm")
    tag(1, 2, att, "RoPE table")
    for layer, (i, final, g) in enumerate(zip(*anchors, strict=True), 1):
        series(i - 5, att, [
            ("DualQuant", "QKV pack"), ("PingPong", "QKV GEMM"),
            ("Packheads", "Q norm, RoPE and pack"), ("Packheads", "K norm, RoPE and pack"),
            ("Packheads", "V pack"), ("Forwardhk", "MXFP8 core"),
            ("pack_value", "Output weight pack"), ("_native_projection", "Output projection"),
        ])
        series(i + 3, norm, [("rms_norm", "Pre-router norm")])
        sink = next(j for j in range(i + 4, final) if "FlatRows" in names[j])
        tag(i + 4, sink, "Router", "Affinity and setup")
        for j in range(sink, sink + 10):
            series(j, "Sinkhorn", [("FlatRows", "Rows") if (j-sink)%2 == 0 else ("FixedColumns", "Columns")])
        cond = next(j for j in range(sink, final) if "VarlenCondition" in names[j])
        for j in range(sink + 10, cond):
            name = names[j]
            op = ("Row quantiles" if "WarpQuantile" in name else
                  "Column quantiles" if "Quantile" in name or "SegmentedByte" in name else
                  "Initial top-k" if "SelectRows" in name else "Checks, prices and loads")
            tag(j, j + 1, "QB", op)
        for j in range(cond, final):
            name = names[j]
            op = ("Condition" if "VarlenCondition" in name else "Quota" if "Quota" in name else
                  "Top-k" if "SelectRows" in name else "Proposals")
            tag(j, j + 1, "Repair", op)
        tag(final, g - 1, "Router", "Metadata and checks")
        series(g - 1, exp, [
            ("QuantKernel", "Pack X"), ("Gathertokens", "Gather"),
            ("QuantKernel", "Pack gate/up weights"), ("PingPong", "Gate/up GEMM"),
            *[("silu", "SwiGLU and AMAX") if "silu" in s else
              ("amax", "Product scale") if "amax" in s else ("ceil", "Product scale")
              for s in names[g + 3:g + 7]],
            ("DualQuant", "Pack product and down weights"), ("PingPong", "Down GEMM"),
        ])
        if "CombineNorm" in names[g + 9] and layer < 8:
            tag(g + 9, g + 10, exp, "Combine, residual and next norm")
        else:
            series(g + 9, exp, [("TokenReduce", "Combine")])
            series(g + 10, norm, [("rms_norm", "Residual and next norm")])
    layer = None
    tag(g + 11, g + 14, head, "Tied projection")
    # Product reconstruction eliminates the standalone save on the last layer.
    loss = g + 14
    if "softmax_warp_forward" not in names[loss]:
        series(loss, exp, [("expert", "Deferred SwiGLU save")])
        loss += 1
    tag(loss, loss + 2, head, "Cross entropy")
    phase = "Backward"
    tag(loss + 2, loss + 6, head, "Cross entropy")
    tag(loss + 6, loss + 8, head, "Tied projection")
    tag(loss + 8, loss + 10, norm, "Final norm and expert boundary")
    assert len(indices("ExpertQuant")) == 8
    for k, p in enumerate(indices("ExpertQuant")):
        layer = 8 - k
        middle = [("Preparetokens", "Gather and pack dY and X"), ("PingPong", "Down dX"),
                  ("Derivative", "GLU gradient and pack")]
        tail = [("PingPong", "Down dW"), ("PingPong", "Gate/up dX"),
                ("PingPong", "Gate/up dW"), ("TokenReduce", "Reduce dX")]
        if "RouteFromIndex" in names[p + 1]:
            middle.insert(0, ("RouteFromIndex", "Route weight gradient"))
            # Full 256-slot panels alternate the route and pack kernels.
            # Older traces and padded schedules use a single pair.
            pairs = 1
            while "RouteFromIndex" in names[p + 1 + pairs * 2]:
                pairs += 1
            middle = middle[:2] * pairs + middle[2:]
            if "TokenReduce" in names[p + len(middle) + 2]:
                tail = [tail[j] for j in (1, 3, 0, 2)]
        else:
            middle.append(("RoutedMovement", "Route weight gradient"))
        series(p, exp, [("ExpertQuant", "Transpose and pack weights"), *middle, *tail])
        end = p + 1 + len(middle) + len(tail)
        sink = next(j for j in range(end, end + 6) if "FixedColumns" in names[j])
        tag(end, sink, "Router", "Metadata")
        for j in range(sink, sink + 10):
            series(j, "Sinkhorn", [("FixedColumns", "Columns") if (j-sink)%2 == 0 else ("FlatRows", "Rows")])
        r = next(j for j in range(sink + 10, sink + 30) if "ResidualGrad" in names[j])
        tag(sink + 10, r, "Router", "Affinity and projection")
        tag(r, r + 3, norm, "Pre-router norm and residual")
        # Restoring O uses a vendor GEMM, optional split-K reduction and BF16 cast.
        dx = next(j for j in range(r + 4, r + 10) if "_projection_dgrad" in names[j])
        if "_restore_o" in names[r + 3]:
            rows[r + 3]["backend"] = "RTX Triton"
            tag(r + 3, r + 4, att, "Restore O")
            tag(r + 4, dx, att, "Output dW")
        else:
            assert dx == r + 4
            series(r + 3, att, [("_project", "Output dW")])
        if "InverseQKVPack" in names[dx + 2]:
            packing = [("InverseQKVPack", "Inverse RoPE and QKV gradient pack"),
                       ("GateTransposes", "QKV weight and X pack")]
        else:
            packing = [("Inversehk", "Inverse RoPE and QK norm"), ("VectorQuad", "QKV pack")]
        series(dx, att, [
            ("_projection_dgrad", "Output dX and pack"),
            ("Backwardhk", "MXFP8 core"), *packing,
            ("PingPong", "QKV dX"), ("PingPong", "QKV dW"),
        ])
        assert "o7682304" in names[dx + 4] and "o2304" in names[dx + 5]
        tag(dx + 6, dx + 9, norm, "Pre-attention norm and residual")
    layer = None
    tag(dx + 9, dx + 12, head, "Embedding")
    tag(dx + 12, dx + 44, "Publication", "Gradient copies")
    tag(dx + 44, dx + 48, "Metrics", "Accuracy")
    assert dx + 48 == len(rows) and all("op" in x for x in rows)


def update_ops(rows):
    if len(rows) != 739 or "amax" not in rows[-6]["name"]:
        raise ValueError("Expected the 303M full split Muon update")
    for i, r in enumerate(rows):
        s = r["name"]
        what = "Optimizer"
        if i < 48:
            op = ("Global norm" if i < 7 else "Clip" if i < 12 else
                  "AdamW" if i < 16 else "Small parameter writeback")
        elif i >= len(rows) - 6:
            op = "Hybrid scale refresh"
        else:
            what = "Muon"
            if "BF16Apply" in s:
                op = "Apply" if "publish_unroll0_" in s else "Apply and publish"
            else:
                op = next(v for k, v in [
                    ("NormMomentum", "Momentum and norm"), ("FinishNorm", "Finish norm"),
                    ("NormalizeBF16", "Normalize"), ("SymGramwidth768", "Gram"),
                    ("SymGramwidth256", "Polynomial"),
                ] if k in s)
        r.update(phase="Update", component=what, op=op)


def attribute(rows):
    """Divide each interval equally among concurrent kernels and copy engines."""
    events = sorted((row[key], sign, i) for i, row in enumerate(rows)
                    for key, sign in (("start", 1), ("end", -1)))
    active = set()
    last = events[0][0]
    gaps = 0
    for t, sign, i in events:
        if not active:
            gaps += t - last
        for j in active:
            rows[j]["ns"] += (t - last) / len(active)
        (active.add if sign == 1 else active.remove)(i)
        last = t
    assert abs(sum(r["ns"] for r in rows) + gaps - (last - events[0][0])) < 1
    return gaps


def trace(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        groups, extras = defaultdict(list), defaultdict(list)
        for row in db.execute("""select start,end,correlationId g,s.value name,d.value symbol,
               registersPerThread regs,dynamicSharedMemory smem,gridX,gridY,gridZ,blockX,blockY,blockZ
               from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
               join StringIds d on d.id=k.demangledName order by start"""):
            r = dict(row)
            for key in ("grid", "block"):
                r[key] = [r.pop(key + x) for x in "XYZ"]
            r.update(backend=backend(r["name"]), ns=0)
            groups[r.pop("g")].append(r)
        for kind in ("MEMCPY", "MEMSET"):
            for r in db.execute(f"select * from CUPTI_ACTIVITY_KIND_{kind}"):
                extras[r["correlationId"]].append(dict(
                    start=r["start"], end=r["end"], ns=0, component="Graph overhead",
                    backend="CUDA", op=kind, size=r["bytes"],
                ))
    assert len(groups) == 40
    steps = []
    for i, (g, rows) in enumerate(groups.items()):
        if i % 4 == 0:
            steps.append([])
            model_ops(rows)
        elif i % 4 == 3:
            update_ops(rows)
        else:
            assert len(rows) == 1
            rows[0].update(phase="Update", component="Optimizer", op="LR fills")
        for row in extras[g]:
            row["phase"] = "Model" if i % 4 == 0 else "Update"
        merged = rows + extras[g]
        gap = attribute(merged)
        if i % 4:
            gap += min(r["start"] for r in merged) - prior_end
        prior_end = max(r["end"] for r in merged)
        steps[-1].extend(merged)
        steps[-1].append(dict(phase="Model" if i % 4 == 0 else "Update", component="Graph overhead",
                              op="Gaps", backend="CUDA", ns=gap))
    return steps


def attach(step, counters, source="counters"):
    """NCU serializes Muon branches. Preserve order inside identical launch families."""
    rows = [r for r in step if "name" in r and r["op"] != "Condition"]
    if len(rows) != len(counters):
        raise ValueError(f"Expected {len(rows)} counter rows, got {len(counters)}")
    muon = defaultdict(list)

    def signature(r):
        return r["name"], tuple(r["grid"]), tuple(r["block"])

    for r, c in zip(rows, counters, strict=True):
        if r["component"] == "Muon":
            muon[signature(c)].append(c)
    for r, c in zip(rows, counters, strict=True):
        if r["component"] == "Muon":
            c = muon[signature(r)].pop(0)
        if r["name"] not in c["name"] or signature(r)[1:] != signature(c)[1:]:
            raise ValueError(f"Unexpected counter for {r['op']} ({r['name'][:64]})")
        r[source] = c["counters"]


def summarize(steps, fields):
    categories = defaultdict(lambda: [[] for _ in steps])
    for i, step in enumerate(steps):
        for r in step:
            categories[tuple(r[k] for k in fields)][i].append(r)
    for keys, groups in categories.items():
        samples = [sum(r["ns"] for r in group) / 1e6 for group in groups]
        result = dict(zip(fields, keys, strict=True))
        result.update(mean_ms=statistics.mean(samples), min_ms=min(samples), max_ms=max(samples),
                      launches=statistics.mean(sum("name" in r for r in group) for group in groups))
        measured = [r for r in groups[0] if "counters" in r]
        if measured:
            ns = sum(r["ns"] for r in measured)
            for k in measured[0]["counters"]:
                # The multi-pass run can produce impossible warp ratios.
                if k in ("ncu_ns", "short", "occupancy"):
                    continue
                if k in ("read", "write", "l2", "local_ld", "local_st"):
                    result[k] = sum(r["counters"][k] for r in measured)
                else:
                    result[k] = sum(r["counters"][k] * r["ns"] for r in measured) / ns
            if "warps" in measured[0]:
                valid = [r for r in measured if 0 <= r["warps"]["occupancy"] <= 100]
                if len(valid) == len(measured):
                    result["occupancy"] = sum(r["warps"]["occupancy"] * r["ns"] for r in valid) / ns
            if "traffic" in measured[0]:
                for key in ("read", "write"):
                    result["single_" + key] = sum(r["traffic"][key] for r in measured)
        yield {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


def build(root):
    steps = trace(root / "step.sqlite")
    events = json.loads((root / "events.json").read_text())
    if (root / "node.csv").is_file():
        attach(steps[0], read_ncu(root / "node.csv"))
        if (root / "traffic.csv").is_file():
            attach(steps[0], read_ncu(root / "traffic.csv", traffic=True), "traffic")
        if (root / "occupancy.csv").is_file():
            attach(steps[0], read_ncu(root / "occupancy.csv", only={"occupancy"}), "warps")
    tables = {name: list(summarize(steps, keys)) for name, keys in {
        "phase": ["phase"], "component": ["phase", "component"],
        "operation": ["phase", "component", "op"], "backend": ["backend"],
    }.items()}
    tables["samples"] = [dict(
        groups=events["groups"][i], kernels=sum("name" in r for r in step),
        rounds=[sum(r["op"] == "Condition" and r.get("layer") == l for r in step) - 2
                for l in range(1, 9)],
        operations=list(summarize([step], ["phase", "component", "op"])),
    ) for i, step in enumerate(steps)]
    if (root / "node.csv").is_file() and tables["samples"][0]["rounds"] != events["signature"]["rounds"]:
        raise ValueError("Trace and counter replay used different repair rounds")
    return dict(events=events, **tables), steps


def export(output, arms):
    output.mkdir(exist_ok=True, parents=True)
    results, records = {}, []
    for path in arms:
        result, steps = build(path)
        name = path.name
        results[name] = result
        records.extend(dict(arm=name, **r) for r in result["operation"])
        with gzip.open(output / f"{name}.json.gz", "wt") as f:
            json.dump(steps, f, separators=(",", ":"))
    (output / "summary.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")
    with (output / "operations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in records for k in row),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("arms", type=Path, nargs="+")
    args = parser.parse_args()
    export(args.output, args.arms)
