"""Compare pooled price updates and exact repair on saved trained routing inputs."""

import argparse
import json
import time
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import torch

from .compare_masked_updates import order, paired
from .parallel_qb import bounded_tie, build, ref


def run(data, keys, reverse, stable=False, recipes=None):
    e = data["e"]
    n = e * 256
    samples = [s for batch in data["batches"] for s in batch]
    assert len(samples) == (18 if e == 32 else 12)
    plans, graphs, stats = {}, {}, {}
    for key in keys[::-1] if reverse else keys:
        recipe = recipes.get(key, {}) if recipes else {}
        b = 4 if recipe else 1 if key == "base" else int(key)
        print("build", key, flush=True)
        with patch.object(
            ref,
            "_deterministic_tie_break",
            bounded_tie if stable else ref._deterministic_tie_break,
        ):
            plan = plans[key] = build(samples[0]["x"], b, fast=key != "base", **recipe)

        def launch(plan=plan, b=b):
            out = []
            for sample in samples:
                ids = plan(sample["x"])
                out.append(ids if b == 1 else ids.bitwise_and(e - 1))
            return out

        entries = []
        for i, s in enumerate(samples):
            x = s["x"]
            original = s["ids"]
            ids = plan(x)
            assert (plan.loads == 1024 // b).all()
            assert (
                ids // e == torch.arange(n, device=x.device)[:, None] // (n // b)
            ).all()
            assert (ids.flatten().bincount(minlength=e * b) == 1024 // b).all()
            assert (ids.sort(1).values.diff(dim=1) > 0).all()
            local = ids % e
            if b == 1 and not stable:
                assert torch.equal(local, original) and int(plan.phase) == s["rounds"]
            differences = None
            if not recipe and (i in (0, len(samples) - 1) or (b == 1 and stable)):
                expected = torch.cat(
                    [ref.balanced_dual_price(y, top_k=4) for y in x.chunk(b)]
                )
                differences = int((local != expected).sum())
                if stable or b > 1 or e == 32:
                    assert differences == 0, (key, i, differences)
                elif differences:
                    print("eager difference", key, i, differences, flush=True)
            common = (local[:, :, None] == original[:, None, :]).any(2)
            entries.append(
                {
                    "index": i,
                    "eager_id_differences": differences,
                    "rounds": int(plan.phase),
                    "changed": float((~common).float().mean()),
                    "mass": float(x.gather(1, local).sum(1).mean()),
                }
            )
        stats[key] = entries
        for sample, entry in zip(samples, entries, strict=True):
            plan.scores.copy_(sample["x"])
            plan.initializer_graph.replay()
            entry["surplus"] = int((plan.loads - 1024 // b).clamp_min(0).sum())

        print(
            "checked",
            key,
            round(mean(x["rounds"] for x in entries), 2),
            round(mean(x["changed"] for x in entries), 4),
            flush=True,
        )
        expected = launch()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            out = launch()
        g.replay()
        assert all(torch.equal(x, y) for x, y in zip(out, expected, strict=True))
        graphs[key] = g, out, expected
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    repeats = 8 if e == 32 else 3

    def measure(k, init=False):
        g = graphs[k][0]
        if init:
            g = plans[k].initializer_graph
        start.record()
        for _ in range(repeats * (len(samples) if init else 1)):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / (repeats * len(samples))

    for k in keys:
        measure(k)
    rows = []
    for group in range(4):
        if group:
            time.sleep(4)
        for k in order(keys, group, reverse):
            rows.append(
                {
                    "group": group,
                    "key": k,
                    "us": measure(k),
                    "init_us": measure(k, True),
                }
            )
    pairs = {}
    for k in keys:
        _, out, expected = graphs[k]
        assert all(torch.equal(x, y) for x, y in zip(out, expected, strict=True))
        pairs[k] = paired(rows, "1", k, "us")
        print(
            "speed",
            e,
            k,
            round(median(r["us"] for r in rows if r["key"] == k), 2),
            round(pairs[k]["speed"], 4),
            flush=True,
        )
    if stable:
        for key in keys:
            for item, glob, entry in zip(
                graphs[key][1], graphs["1"][1], stats[key], strict=True
            ):
                entry["vs_stable"] = float(
                    (~(item[:, :, None] == glob[:, None, :]).any(2)).float().mean()
                )
                if key == "base":
                    assert torch.equal(item, glob)
    return {
        "stable": stable,
        "recipes": recipes,
        "e": e,
        "board": data["board"],
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "repeats": repeats,
        "stats": stats,
        "rows": rows,
        "pairs": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--stable", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose fresh output")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        data = torch.load(a.src, map_location="cuda", weights_only=True)
        keys = ["base", "1", "2", "4", "8", "16"]
        if data["e"] == 128:
            keys.append("32")
        result = run(data, keys, a.reverse, a.stable)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
