"""Verify dX panel tuning and paired H128 decoder trajectories."""

from math import isfinite
from statistics import median

from .report_situ_h128_batch import ROOT as BASE
from .report_situ_h128_batch import audit, load, panel_width, phase_rows, save
from .report_situ_h128_prenorm import row, validate

ROOT = BASE / "dx"


def verify(run, ref, screen, *, cast=False, stripe=False):
    assert run.get("graph_cast", False) is cast
    width = panel_width(screen, ref, dx=True)
    expected = dict(ref["nv"], dx_panel=width)
    if stripe:
        expected["dy_tile"] = "64x64x128_stripe64"
    assert run["nv"] == expected
    audit(run)
    for key in ref.keys() - {
        "groups",
        "ratios",
        "gain",
        "setup",
        "nv",
        "phase_ms",
        "search_s",
        "resident_bytes",
    }:
        assert run[key] == ref[key], key
    for key in ("mx", "publish"):
        assert 0 < run["resident_bytes"][key] <= run["setup"][key]["peak_extra_bytes"]
        assert 0 < run["setup"][key]["seconds"] < float("inf")
    return width


def movement(probe, ref):
    assert all(probe[k] == ref[k] for k in ("bank", "device", "torch"))
    assert probe["fields"] == ["tile_k", "wide_dx", "vector", "lanes", "threads"]
    for key in ("dx", "combine"):
        kernels = [(128, False)]
        if key == "dx":
            kernels.extend([(128, True), (256, False)])
        plans = [
            [tile, wide, vec, lanes, threads]
            for tile, wide in kernels
            for vec, lanes in ((4, 32), (8, 16), (8, 8), (4, 16))
            for threads in (128, 64, 256)
        ]
        assert [r["plan"] for r in probe[key]] == plans
        for r in probe[key]:
            assert len(r["us"]) == 8 and all(0 < t and isfinite(t) for t in r["us"])
            assert r["median_us"] == median(r["us"])
            yield {
                "experts": ref["experts"],
                "phase": key,
                **dict(zip(probe["fields"], r["plan"], strict=True)),
                "p50_us": r["median_us"],
                "speed": probe[key][0]["median_us"] / r["median_us"],
            }


def layouts(probe, ref):
    assert probe["shape"] == ref["bank"]
    keys = [
        "base",
        *(
            f"{c}x{t}_packed1_wide1_stripe{w}"
            for c, t in ((64, 256), (64, 128), (32, 128))
            for w in (0, 64, 128, 256)
        ),
    ]
    assert list(probe["samples_us"]) == keys
    base = median(probe["samples_us"][keys[1]])
    for key, samples in probe["samples_us"].items():
        assert len(samples) == 12 and all(0 < t and isfinite(t) for t in samples)
        yield {
            "experts": ref["experts"],
            "layout": key,
            "us": median(samples),
            "gain": base / median(samples),
        }


def report(root=ROOT):
    phases, times, summary, probes = [], [], [], []
    stripes = []
    for e in (64, 128):
        ref = load(root.parent / "prenorm" / f"hpr{e}head.json")
        validate(ref, load(root.parent / f"hpool{e}x32panel.json"), "head")
        screen = load(root / f"hdx{e}.json")
        run = load(root / f"hdxmodel{e}.json")
        verify(run, ref, screen)
        cast = load(root / f"hdxcast{e}.json")
        verify(cast, ref, screen, cast=True)
        order = load(root / f"hdxorder{e}.json")
        verify(order, ref, screen, cast=True, stripe=True)
        (probe,) = load(root / f"hdxstripe{e}.json")
        stripes.extend(layouts(probe, ref))
        probes.extend(movement(load(root / f"hdxmove{e}.json"), ref))
        phases.extend(phase_rows(e, "routed", screen["routed"]))
        variants = [("head", ref), ("dx", run), ("cast", cast), ("stripe", order)]
        if e == 64:
            repeat = load(root / "hdxrepeat64.json")
            verify(repeat, ref, screen, cast=True, stripe=True)
            variants.append(("repeat", repeat))
        for label, r in variants:
            mx, nv = [row(r, label, key) for key in ("mx", "publish")]
            times.extend([mx, nv])
            summary.append(
                {
                    "experts": e,
                    "variant": label,
                    "dx_panel": r["nv"]["dx_panel"],
                    "mx_ms": mx["p50_ms"],
                    "nv_ms": nv["p50_ms"],
                    "joint": mx["joint_ms"] / nv["joint_ms"],
                    "speed": mx["p50_ms"] / nv["p50_ms"],
                    "min_group": min(r["ratios"]),
                    "targets_s": nv["targets_s"],
                    "remaining_ms": nv["p50_ms"] - mx["p50_ms"] / 1.30,
                    "nv_peak_mib": nv["setup_peak_extra_mib"],
                }
            )
    return {
        "phases": phases,
        "times": times,
        "summary": summary,
        "movement": probes,
        "stripes": stripes,
    }


if __name__ == "__main__":
    save(ROOT, report())
