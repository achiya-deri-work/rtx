"""Compare graph-only, ordinary block and metric-inclusive clocks on E128."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import mean, median

from .report_nvfp4_tail import write
from .report_situ_dense_muon import BASE
from .report_situ_h128_dx import load
from .report_situ_h128_half import summary
from .report_situ_h128_scale import hashes
from .report_situ_share_dy import verify
from .score_nvfp4_goal import quantile


def boundaries(record, key):
    blocks = record["boundaries"][key]
    times = [t for group in record["groups"] for t in group[key]]
    n = record["repeats"]
    if len(blocks) != 16 or n != 32:
        raise ValueError("Expected 16 blocks of 32 updates")
    graph, gaps, wall, outside = [], [], [], []
    for block, ms in zip(blocks, times, strict=True):
        spans, between = block["graph_ms"], block["gaps_us"]
        edges = block["first_us"] + block["last_us"]
        total = sum(spans) + (sum(between) + edges) / 1000
        if (
            len(spans) != n
            or len(between) != n - 1
            or not all(
                isfinite(v) and v > 0
                for v in [*spans, *between, edges, block["wall_ms"]]
            )
            or abs(total - ms * n) > 0.002
        ):
            raise ValueError(
                "Graph and boundary intervals must reconstruct the CUDA block"
            )
        graph.append(mean(spans))
        gaps.extend(between)
        wall.append(block["wall_ms"])
        outside.append((sum(between) + edges) / n)
    return dict(
        tokens=record["tokens"],
        arm=key,
        graph_ms=median(graph),
        block_ms=median(times),
        wall_ms=median(wall),
        outside_graph_us=median(outside),
        wall_extra_us=1000 * median(w - t for w, t in zip(wall, times, strict=True)),
        **{f"gap_p{p}_us": quantile(gaps, p / 100) for p in (50, 95, 99)},
    )


def verify_registered(record, prototype):
    # The prototype intercepted two parent modes. The new schedule is
    # carried explicitly in both NVFP4 plans through torch.compile.
    expected = dict(
        prototype,
        nv=dict(prototype["nv"], adjoint="paired_panel"),
        selected=dict(
            prototype["selected"],
            sharednv=dict(
                prototype["selected"]["sharednv"], adjoint_path="paired_panel"
            ),
        ),
    )
    verify(record, expected)


def verify_winners(root, gpu, registered):
    tuned = load(root / f"update{gpu}winners.json")
    expected = dict(registered)
    expected["nv"] = load(root / f"routed{gpu}" / "reload.json")["winner"]
    expected["selected"] = dict(
        registered["selected"],
        sharednv=load(root / f"shared{gpu}" / "reload.json")["winner"],
    )
    if expected["nv"]["adjoint"] == "paired_stream":
        prior = registered["hidden_panels"]
        expected["hidden_panels"] = dict(
            prior, routed=None, calls={"shared": prior["calls"]["shared"]}
        )
    verify(tuned, expected)
    return tuned


def tuning(root, ref, bank, gpu):
    path = root / f"{bank}{gpu}"
    cold = load(path / "cold.json")
    hot = load(path / "reload.json")
    assert cold["device"] == hot["device"] == ref["device"]
    assert cold["tokens"] == hot["tokens"] == ref["tokens"]
    assert cold["winner"] == hot["winner"]
    assert 0 < cold["seconds"] and 0 < hot["seconds"]
    assert cold["trials"] == 8 and hot["trials"] == 0
    rows = cold["observations"]
    field = "adjoint" if bank == "routed" else "adjoint_path"
    assert all(0 < r["ms"] < float("inf") for r in rows)
    selected = next(
        r for r in rows if all(cold["winner"][k] == v for k, v in r["plan"].items())
    )
    if bank == "routed":
        panels = [r for r in rows if r["plan"][field] == "paired_panel"]
        assert len(panels) == 1 + gpu
        for r in panels:
            assert any(
                t["plan"] == dict(r["plan"], adjoint="paired_stream") for t in rows
            )
    assert any(r["plan"][field] == "paired_panel" for r in rows)
    return {
        "tokens": ref["tokens"],
        "bank": bank,
        "selected": cold["winner"][field],
        "median_ms": selected["ms"],
        "trials": cold["trials"],
        "cold_s": cold["seconds"],
        "reload_trials": hot["trials"],
        "reload_ms": hot["seconds"] * 1000,
    }


def report(root):
    steps, clocks, screen, searches = [], [], [], []
    for gpu in (1, 0):
        name = f"update{gpu}.json"
        ref = load(BASE / "dense_muon" / name)
        trial = load(root / name)
        audit = load(root / f"update{gpu}audit.json")
        probe = load(root / f"screen{gpu}.json")
        assert (ref["data"], ref["validation"]) == hashes(ref["tokens"])
        for field in ("tokens", "device", "torch"):
            assert probe[field] == ref[field]
        for label, r in (("grouped", ref), ("panels", trial), ("audit", audit)):
            if r is not ref:
                verify(r, ref)
                plan = r["hidden_panels"]
                assert plan["routed"] == [65536, True, False]
                assert plan["shared"] == [16384, True, bool(gpu)]
                assert plan["calls"]["shared"] == plan["calls"]["routed"] >= r["depth"]
            steps.append(summary(r, label))
        registered = load(root / f"update{gpu}registered.json")
        verify_registered(registered, trial)
        steps.append(summary(registered, "registered"))
        steps.append(summary(verify_winners(root, gpu, registered), "winners"))
        for bank in ("routed", "shared"):
            searches.append(tuning(root, ref, bank, gpu))
            rows = probe[bank]
            assert rows[0]["plan"] is None
            assert len(rows) == (11 if bank == "routed" else 16)
            for row in rows:
                assert len(row["us"]) == 8 and all(
                    0 < v < float("inf") for v in row["us"]
                )
            base = median(rows[0]["us"])
            (chosen,) = [r for r in rows if r["plan"] == trial["hidden_panels"][bank]]
            selected = median(chosen["us"])
            screen.append(
                {
                    "tokens": ref["tokens"],
                    "bank": bank,
                    "original_us": base,
                    "selected_us": selected,
                    "gain": base / selected,
                }
            )
        mx, nv = (boundaries(audit, k) for k in ("mx", "publish"))
        clocks.extend([mx, nv])
        print(ref["tokens"], mx, nv)
        print({key: mx[key] / nv[key] for key in ("graph_ms", "block_ms", "wall_ms")})
    write(root / "steps.csv", steps)
    write(root / "boundaries.csv", clocks)
    write(root / "screen.csv", screen)
    write(root / "tuning.csv", searches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
