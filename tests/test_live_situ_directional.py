"""Guard paired E128 sample attribution, quality checks and timing units."""

from copy import deepcopy

import pytest

from benchmarks import report_live_situ_directional as report


@pytest.mark.parametrize("seed", [711, 712, 713])
@pytest.mark.parametrize("opt", ["muon", "adamw"])
def test_replay(seed, opt):
    root = report.task.ROOT
    doc = report.load(root / f"{opt}{seed}.json")
    report.audit(doc, opt, seed)
    refs = {k: report.load(p) for k, p in report.task.paths(opt, seed).items()}
    assert next(iter(refs)) == ("square" if seed == 711 else "mx")
    for field, value in (
        ("step", 0),
        ("key", "unknown"),
        ("wall_ms", 0),
        ("group", 3),
        ("gpu_ms", float("nan")),
    ):
        bad = deepcopy(doc)
        bad["rows"][0][field] = value
        with pytest.raises(AssertionError):
            report.audit_sequence(bad, refs)
    for name in ("history", "tail"):
        bad = deepcopy(doc)
        bad[name]["directional"][-1][0] += 0.01
        with pytest.raises(AssertionError):
            report.audit_sequence(bad, refs)


@pytest.mark.parametrize("seed,key", [(711, "square"), (713, "mx")])
def test_ratio_and_units(seed, key):
    rows = [
        {"group": g, "key": k, "gpu_ms": 100 * t}
        for g, v in enumerate([25, 30, 40, 50])
        for k, t in ((key, v), ("directional", 25))
        for _ in range(4)
    ]
    r = report.by_clock({"seed": seed, "opt": "muon", "rows": rows}, "gpu_ms")
    assert r["paired"] == pytest.approx(1.4)
    assert r["passing"] == (4 if key == "square" else 2)
    assert r["directional_p99_ms"] == 25
    assert r["directional_targets_s"] == 1310720
