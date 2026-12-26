"""Check H128 precision arms and aggregate aligned-head and prenorm costs."""

from math import isfinite
from statistics import median

from .report_situ_h128_attention import BASE, load, row, verify
from .report_situ_h128_front import save

ROOT = BASE / "prenorm"


def screen(probe, ref):
    assert probe["width"] == ref["bank"][3] and all(
        probe[k] == ref[k] for k in ("torch", "device")
    )
    expected = [
        ("base", 257),
        *((mode, c) for mode in ("dw", "full") for c in (264, 272, 288, 320, 384, 512)),
    ]
    assert len(probe["rows"]) == len(expected)
    rows = []
    for r, (mode, c) in zip(probe["rows"], expected, strict=True):
        assert (r["mode"], r["cols"]) == (mode, c)
        assert len(r["ms"]) == 10 and all(0 < x and isfinite(x) for x in r["ms"])
        assert len(r["rel"]) == len(r["exact"]) == 3 and all(
            0 <= x < 0.001 for x in r["rel"]
        )
        assert all((a == 0) == b for a, b in zip(r["rel"], r["exact"], strict=True))
        if mode == "dw":
            assert all(r["exact"][:2])
        rows.append(
            {
                "experts": ref["experts"],
                "mode": mode,
                "cols": c,
                "median_ms": median(r["ms"]),
                "logit_rel": r["rel"][0],
                "dx_rel": r["rel"][1],
                "dw_rel": r["rel"][2],
            }
        )
    winner = min(rows, key=lambda x: x["median_ms"])
    assert winner["mode"] == "full" and winner["cols"] == 272
    return rows


def validate(run, ref, mode):
    verify(run, ref, "packed")
    assert run.get("align_head", False) is (mode != "original")
    assert run.get("prenorm") == (None if mode in ("original", "head") else mode)


def addmm(probe, ref):
    assert probe["width"] == ref["bank"][3] and all(
        probe[k] == ref[k] for k in ("torch", "device")
    )
    assert probe["paths"] == [[257, True], [257, False], [272, False]]
    assert len(probe["groups_us"]) == 4 and len(probe["relative_errors"]) == 3
    assert all(
        len(group) == 3 and all(len(r) == 4 for r in group)
        for group in probe["groups_us"]
    )
    for i, (width, combined) in enumerate(probe["paths"]):
        samples = [v for group in probe["groups_us"] for v in group[i]]
        assert all(isfinite(x) and x > 0 for x in samples)
        err = probe["relative_errors"][i]
        assert 0 <= err < 0.01
        yield {
            "experts": ref["experts"],
            "columns": width,
            "combined": combined,
            "p50_us": median(samples),
            "min_us": min(samples),
            "max_us": max(samples),
            "error": err,
        }


def report(root=ROOT):
    times, ratios, probes, gradients = [], [], [], []
    for e in (64, 128):
        ref = load(root.parent / f"hpool{e}x32panel.json")
        probes.extend(screen(load(root / f"head{ref['bank'][3]}.json"), ref))
        gradients.extend(addmm(load(root / f"addmm{e}.json"), ref))
        regen = load(root / f"hpr{e}regen.json")
        for mode in ("original", "head", "regen", "early", "residual"):
            if mode == "original":
                run = load(root.parent / "attention" / f"hat{e}packed.json")
            else:
                run = load(root / f"hpr{e}{mode}.json")
            validate(run, ref, mode)
            if mode == "early":
                for key in ("history", "checks"):
                    assert run[key] == regen[key], key
            mx, nv = [row(run, mode, k) for k in ("mx", "publish")]
            times.extend((mx, nv))
            ratios.append(
                {
                    "experts": e,
                    "variant": mode,
                    "median": mx["p50_ms"] / nv["p50_ms"],
                    "worst": min(run["ratios"]),
                    "best": max(run["ratios"]),
                    "fwd_bwd": mx["joint_ms"] / nv["joint_ms"],
                    "remaining_ms": nv["p50_ms"] - mx["p50_ms"] / 1.30,
                    "loss_gap": nv["loss"] - mx["loss"],
                    "accuracy_gap_pp": 100 * (nv["accuracy"] - mx["accuracy"]),
                }
            )
    return {
        "times": times,
        "ratios": ratios,
        "head_screen": probes,
        "gradient": gradients,
    }


if __name__ == "__main__":
    save(ROOT, report())
