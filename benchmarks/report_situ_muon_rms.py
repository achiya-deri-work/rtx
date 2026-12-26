"""Audit master-step RMS separately for each expert and projection."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

from . import measure_situ_muon_rms as study
from . import probe_situ_muon_spectrum as probe
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

ROOT = study.ROOT
load = study.parent.load


def check(data, tokens):
    src = study.parent.ROOT / str(tokens)
    prior = load(src / "setup.json")
    assert data["tokens"] == prior["tokens"] == tokens
    assert data["seed"] == study.SEED
    assert data["hashes"] == load(src / f"{study.SEED}.json")["hashes"]
    for key in ("device", "torch"):
        assert data[key] == prior[key]
    signature = study.adam.layer.writers.tuned.signature
    assert data["source"] == signature(Path(study.__file__))
    assert data["reference"] == signature(src / f"{study.SEED}.json.gz")
    decay, rate = data["rates"]
    assert math.isclose(decay, 1 - 3e-5, rel_tol=1e-7)
    assert math.isclose(rate, -3e-4 * 0.2 * math.sqrt(512), rel_tol=1e-7)
    assert data["metrics"] == [
        "weight",
        "gradient",
        "direction_step",
        "net_step",
        "relative",
    ]
    expected = {
        (s, b, p) for s in study.STEPS for b in range(6) for p in ("gate", "up", "down")
    }
    for step, layer, name, values in data["rows"]:
        assert (step, layer, name) in expected
        expected.remove((step, layer, name))
        assert len(values) == 32
        for row in values:
            weight, _, delta, net, relative = row
            assert all(v > 0 and math.isfinite(v) for v in row)
            assert math.isclose(relative, delta / weight, rel_tol=1e-6)
            assert abs(net - delta) <= (1 - decay + 1e-7) * weight
    assert not expected


def spectrum(root):
    for tokens in (4096, 8192):
        data = load(root / f"spectrum{tokens}.json")
        prior = load(study.parent.ROOT / str(tokens) / "setup.json")
        assert data["device"] == prior["device"] and data["tokens"] == tokens
        assert data["torch"] == prior["torch"]
        assert data["source"] == study.adam.layer.writers.tuned.signature(
            Path(probe.__file__)
        )
        assert data["metrics"] == [
            "actual",
            "predicted",
            "gradient_tail",
            "polynomial_tail",
        ]
        assert set(data["rows"]) == {str(s) for s in study.adam.SEEDS}
        for seed, rows in data["rows"].items():
            assert len(rows) == 36
            for path in ("nv", "mx"):
                for name in ("gate", "up", "down"):
                    group = [
                        (layer, a) for layer, p, k, a in rows if (p, k) == (path, name)
                    ]
                    assert sorted(layer for layer, _ in group) == list(range(6))
                    assert all(len(a) == 32 for _, a in group)
                    metrics = [v for _, a in group for v in a]
                    assert all(0 < v < 1 for row in metrics for v in row)
                    yield {
                        "tokens": tokens,
                        "seed": seed,
                        "path": path,
                        "matrix": name,
                        **{
                            k: mean(v)
                            for k, v in zip(
                                data["metrics"], zip(*metrics, strict=True), strict=True
                            )
                        },
                    }


def report(root):
    result = []
    for t in (4096, 8192):
        for key in ("selected", "mx"):
            data = load(root / str(t) / f"{key}.json")
            check(data, t)
            for step in study.STEPS:
                for name in ("gate", "up", "down"):
                    rows = [
                        v
                        for s, _, k, values in data["rows"]
                        if s == step and k == name
                        for v in values
                    ]
                    w, g, d, net, r = zip(*rows, strict=True)
                    result.append(
                        {
                            "tokens": t,
                            "path": "nvfp4" if key == "selected" else "mxfp8",
                            "step": step,
                            "matrix": name,
                            "count": len(w),
                            "mean_weight_rms": mean(w),
                            "mean_grad_rms": mean(g),
                            "mean_update_rms": mean(d),
                            "mean_net_rms": mean(net),
                            "mean_relative_pct": 100 * mean(r),
                            "nominal_fraction": mean(d) / 6e-5,
                            "min": min(d),
                            "p05": quantile(d, 0.05),
                            "median": median(d),
                            "p95": quantile(d, 0.95),
                            "max": max(d),
                        }
                    )
    write(root / "spectrum.csv", list(spectrum(root)))
    write(root / "summary.csv", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    for r in report(p.parse_args().root):
        print(
            r["tokens"],
            r["path"],
            r["step"],
            r["matrix"],
            round(r["mean_update_rms"] * 1e6, 2),
            round(r["mean_relative_pct"], 3),
        )
