"""Validate H128 pool scaling measurements and compare update and phase costs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .report_situ_h128_front import phase_rows, save, select
from .report_situ_published_model import audit
from .score_nvfp4_goal import quantile

ROOT = Path("docs/nvfp4_goal/published_grid/model/batch")


def load(path):
    return json.loads(path.read_text())


def panel_width(p, baseline, *, dx=False):
    for key in ("bank", "nv", "torch", "device"):
        assert p[key] == baseline[key]
    e, _, _, width, _ = p["bank"]
    assert p.get("axis", "down") == ("dx" if dx else "down")
    choices = (
        (p["nv"]["dx_panel"], 128, 256, width // 2)
        if dx
        else (p["nv"]["down_panel"], 128, 256, width)
    )
    assert set(p["screen"]) == {str(x) for x in choices} | {"mx"}
    for r in p["screen"].values():
        assert len(r["checks"]) == 5 and all(
            0.85 < c <= 1.00001 and 0 <= err < 0.6 for c, err in r["checks"]
        )
        assert len(r["ms"]) == 3 and all(0 < x < math.inf for x in r["ms"])
    assert p["winner"] == min(
        choices, key=lambda w: p["screen"][str(w)]["ms"][2 if dx else 0]
    )
    for mode, name in (("mx", "mx"), ("nv", str(p["winner"]))):
        assert p["routed"]["checks"][mode] == p["screen"][name]["checks"]
    list(phase_rows(e, "routed", p["routed"]))
    return p["winner"]


def check(run, e, tokens, base=ROOT.parent, panel=None):
    audit(run)
    ref = load(base / "muon" / f"hmuon{e}mx.json")
    for k in (
        "seed",
        "depth",
        "opt",
        "schedule",
        "router",
        "reverse",
        "device",
        "torch",
        "init",
        "params",
        "control",
        "experts",
    ):
        assert run[k] == ref[k], k
    assert (
        run["tokens"] == tokens and run["seq"] == 512 and run["front"] == "ordered_fp32"
    )
    assert run["selected"] == select(load(base / "front" / f"hopt{e}.json"))
    bank = load(base.parent / f"reg{e}0.json")
    count, _, k, width, h = bank["shape"]
    if panel is not None:
        bank["nv"]["down_panel"] = panel
    assert run["nv"] == bank["nv"] and run["mx_variant"] == 2
    assert run["bank"] == [count, tokens * k // e, k, width, h]
    assert count == e and (tokens * k) % (128 * count) == 0
    a, b = "ABBABAAB", "BAABABBA"
    if ref["reverse"]:
        a, b = b, a
    assert run["orders"] == [a, b, b, a] and run["repeats"] == 32 and run["gap_s"] == 4
    for key in ("mx", "publish"):
        assert 0 < run["resident_bytes"][key] <= run["setup"][key]["peak_extra_bytes"]
        assert 0 < run["setup"][key]["seconds"] < math.inf


def validate_variant(run, baseline, suffix, panel=None):
    key = "matched_narrow" if suffix == "byte" else "matched_streaming"
    assert run[key] == f"hpool{baseline['experts']}x{baseline['tokens'] // 1024}.json"
    for key in (
        "bank",
        "history",
        "checks",
        "data",
        "validation",
        "init",
        "selected",
        "schedule",
    ):
        assert run[key] == baseline[key], key
    expected = baseline["nv"].copy()
    if panel is not None:
        expected["down_panel"] = panel
    assert run["nv"] == expected


def output_rows(root):
    run = load(root / "oreview128.json")
    base = load(root / "layers128x32.json")
    for k in ("bank", "tokens", "torch", "device"):
        assert run[k] == base[k]
    expected = base["selected"].copy()
    for mode in ("nv", "mx"):
        rows = run["screen"][mode]
        key = "out" + mode
        assert rows[0]["config"] == expected[key] and rows[0]["exact"] is True
        assert len(rows) == 4
        for row in rows:
            cfg = row["config"]
            if mode == "nv":
                assert cfg[1:] == expected[key][1:]
            else:
                assert cfg == dict(expected[key], f=cfg["f"])
            assert len(row["ms"]) == 3 and all(0 < t < math.inf for t in row["ms"])
            assert len(row["errors"]) == 3 and all(
                0.85 < c <= 1.00001 and 0 <= err < 0.6 for c, err in row["errors"]
            )
        best = min((r for r in rows if r["exact"]), key=lambda r: r["ms"][0])
        if best["ms"][0] <= rows[0]["ms"][0] * 0.985:
            expected[key] = best["config"]
    assert run["selected"] == expected
    return list(phase_rows(128, "out", run["out"]))


def report(root=ROOT):
    times, ratios, layers = [], [], []
    panels = []
    for n in (16, 32):
        tokens = n * 1024
        seen = []
        for e, suffix in (
            (64, ""),
            (128, ""),
            (128, "byte"),
            (64, "stripe"),
            (128, "stripe"),
            (64, "panel"),
            (128, "panel"),
        ):
            if suffix == "panel" and e == 128 and n == 16:
                continue  # already passed both directions on the original schedule
            run = load(root / f"hpool{e}x{n}{suffix}.json")
            backend = "byte" if suffix or e == 64 else "narrow"
            panel = None
            if suffix == "panel":
                assert run["panels"] == f"panel{e}x{n}.json"
                selected = load(root / run["panels"])
                panel = panel_width(selected, load(root / f"hpool{e}x{n}.json"))
                panels.extend(
                    {"tokens": tokens, "down_panel": panel, **r}
                    for r in phase_rows(e, "routed", selected["routed"])
                )
            else:
                assert "panels" not in run
            if suffix:
                validate_variant(run, load(root / f"hpool{e}x{n}.json"), suffix, panel)
            else:
                assert "matched_narrow" not in run and "matched_streaming" not in run
                phase = load(root / f"layers{e}x{n}.json")
                for name in (
                    "bank",
                    "nv",
                    "mx_variant",
                    "selected",
                    "device",
                    "torch",
                    "tokens",
                ):
                    assert phase[name] == run[name]
                for role in ("qkv", "out", "shared", "routed"):
                    layers.extend(
                        {"tokens": tokens, **row}
                        for row in phase_rows(e, role, phase[role])
                    )
            check(run, e, tokens, root.parent, panel)
            seen.append((run["data"], run["validation"]))
            arms = []
            for key in ("mx", "publish"):
                samples = [v for g in run["groups"] for v in g[key]]
                f, b, u = map(median, zip(*run["phase_ms"][key], strict=True))
                joint = median(x + y for x, y, _ in run["phase_ms"][key])
                r = {
                    "experts": e,
                    "tokens": tokens,
                    "columns": backend,
                    "striped": suffix in ("stripe", "panel"),
                    "down_panel": run["nv"]["down_panel"],
                    "capacity": run["bank"][1],
                    "arm": key,
                    "p50": median(samples),
                    "p95": quantile(samples, 0.95),
                    "p99": quantile(samples, 0.99),
                    "targets_s": round(tokens * 1000 / median(samples)),
                    "forward": f,
                    "backward": b,
                    "joint": joint,
                    "clip_update": u,
                    "resident_mib": run["resident_bytes"][key] / 2**20,
                    "setup_s": run["setup"][key]["seconds"],
                    "setup_peak_extra_mib": run["setup"][key]["peak_extra_bytes"]
                    / 2**20,
                    "loss": run["checks"][-1]["validation"][key][0],
                    "accuracy": run["checks"][-1]["validation"][key][1],
                }
                times.append(r)
                arms.append(r)
            mx, nv = arms
            ratios.append(
                dict(
                    experts=e,
                    tokens=tokens,
                    columns=backend,
                    striped=suffix in ("stripe", "panel"),
                    down_panel=run["nv"]["down_panel"],
                    paired=run["gain"],
                    pooled=mx["p50"] / nv["p50"],
                    minimum=min(run["ratios"]),
                    maximum=max(run["ratios"]),
                    **{
                        name: mx[name] / nv[name]
                        for name in ("forward", "backward", "joint", "clip_update")
                    },
                    gap_ms=nv["p50"] - mx["p50"] / 1.30,
                    passed=min(run["ratios"]) >= 1.30,
                )
            )
        assert len(set(seen)) == 1
    return {
        "timings": times,
        "speedups": ratios,
        "layers": layers,
        "panels": panels,
        "output": output_rows(root),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    root = parser.parse_args().root
    save(root, report(root))
