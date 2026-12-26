"""Guard the matched-energy comparison and its measured master changes."""

from math import sqrt

import pytest

from benchmarks import report_situ_muon_relative as audit

study = audit.study


def test_energy_and_ratio():
    for rule, (gu, down) in study.FACTORS.items():
        total = sqrt((2 * gu * gu + down * down) / 3)
        assert total == pytest.approx(1 if rule in ("exact", "relative") else 5 / 6)
        assert down / gu == pytest.approx(
            1 / sqrt(12) if rule in ("relative", "down") else 1
        )


def first():
    root = study.ROOT / "8192"
    return audit.load(root / "relative_731.json"), audit.load(
        audit.exact.ROOT / "8192/731.json"
    )


@pytest.mark.parametrize("field", ["plan", "factors", "source", "replay", "device"])
def test_control(field):
    meta = audit.load(study.ROOT / "8192/setup.json")
    if field == "plan":
        meta["plans"][0] = "other"
    elif field == "factors":
        meta["factors"]["relative"].reverse()
    elif field == "source":
        meta["sources"]["extra"] = {}
    elif field == "replay":
        meta["mx"]["history"][-1][0] += 0.001
    elif field == "device":
        meta["device"] = "elsewhere"
    with pytest.raises(AssertionError):
        audit.setup(8192, meta)


@pytest.mark.parametrize(
    "field", ["step", "decay", "swapped", "repeated", "missing", "rate", "nonfinite"]
)
def test_measurements(field):
    d, _ = first()
    rows = d["probes"]["selected"]
    a = rows[0][3][0]
    if field == "step":
        rows[0][0] = 2
    elif field == "decay":
        a[3] += 1e-5
    elif field == "swapped":
        rows[0][3], rows[2][3] = rows[2][3], rows[0][3]
    elif field == "repeated":
        rows[-1] = rows[0]
    elif field == "missing":
        rows.pop()
    elif field == "rate":
        a[2] *= 1.001
        a[4] *= 1.001
    elif field == "nonfinite":
        a[1] = float("nan")
    with pytest.raises(AssertionError):
        list(audit.probes(rows, "relative"))


@pytest.mark.parametrize(
    "field", ["hash", "seed", "rule", "history", "init", "rng", "loss", "unchanged"]
)
def test_intervention(field):
    d, control = first()
    if field == "hash":
        d["hashes"][0] = "x"
    elif field == "seed":
        d["seed"] = 732
    elif field == "rule":
        d["rule"] = "reduced"
    elif field == "history":
        d["mx"]["history"].pop()
    elif field == "init":
        d["mx"]["init"] = "x"
    elif field == "rng":
        d["selected"]["records"][6]["rng"] = "x"
    elif field == "loss":
        d["mx"]["records"][9]["common"][0] = float("nan")
    elif field == "unchanged":
        d["selected"] = control["selected"]
    with pytest.raises(AssertionError):
        list(audit.trial(8192, 731, "relative", d, control))


def test_tables(tmp_path):
    from benchmarks import plot_situ_muon_relative as plot

    for t in ("4096", "8192"):
        (tmp_path / t).symlink_to((study.ROOT / t).resolve(), target_is_directory=True)
    summary = audit.report(tmp_path)
    assert len(summary) == 432
    for t in (4096, 8192):
        rows = [
            r
            for r in summary
            if r["tokens"] == t
            and r["start"] == 800
            and r["metric"] == "loss"
            and r["view"] == "native"
        ]
        stats = {(r["rule"], r["minus"], r["key"]): r for r in rows}
        for rule, base in audit.CONTRASTS:
            for k in ("mean", "s731", "s732", "s733"):
                diff = stats[rule, base, "gap"][k]
                assert diff == pytest.approx(
                    stats[rule, "", "gap"][k] - stats[base, "", "gap"][k]
                )
                assert diff == pytest.approx(
                    stats[rule, base, "nv"][k] - stats[rule, base, "mx"][k]
                )
    plot.render(tmp_path)
    for name in (
        "scores.csv",
        "summary.csv",
        "steps.csv",
        "clipping.csv",
        "index.html",
    ):
        assert (tmp_path / name).read_bytes() == (study.ROOT / name).read_bytes()
