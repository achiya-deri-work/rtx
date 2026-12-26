"""Reject dX speedups with different arithmetic, inputs, timing or schedules."""

import pytest

from benchmarks.report_situ_h128_dx import ROOT, load, movement, report, save, verify


def test_dx_archive(tmp_path):
    data = report()
    assert len(data["times"]) == 18
    assert len(data["movement"]) == 96
    assert len(data["phases"]) == 6
    assert len(data["summary"]) == 9
    assert len(data["stripes"]) == 26
    save(tmp_path, data)
    for key in data:
        assert (tmp_path / f"{key}.csv").read_bytes() == (
            ROOT / f"{key}.csv"
        ).read_bytes()


@pytest.mark.parametrize(
    "field",
    [
        "history",
        "checks",
        "dx_panel",
        "schedule",
        "cast",
        "timing",
        "winner",
        "axis",
        "probe",
    ],
)
def test_reject(field):
    run = load(ROOT / "hdxcast64.json")
    ref = load(ROOT.parent / "prenorm" / "hpr64head.json")
    screen = load(ROOT / "hdx64.json")
    probe = load(ROOT / "hdxmove64.json")
    if field == "history":
        run["history"]["publish"][1][0] += 0.001
    elif field == "checks":
        run["checks"][1]["validation"]["mx"][0] += 0.001
    elif field == "dx_panel":
        run["nv"]["dx_panel"] = 0
    elif field == "schedule":
        run["nv"]["dx_k128"] = False
    elif field == "cast":
        del run["graph_cast"]
    elif field == "timing":
        run["groups"][1]["publish"][0] = float("inf")
    elif field == "winner":
        screen["screen"]["0"]["ms"][2] = 0.01
    elif field == "axis":
        screen["axis"] = "down"
    elif field == "probe":
        probe["dx"][1]["us"].pop()
    with pytest.raises(AssertionError):
        verify(run, ref, screen, cast=True)
        list(movement(probe, ref))


@pytest.mark.parametrize("e,striped", [(64, True), (128, False)])
def test_first_hit_archive(e, striped):
    import json
    from statistics import median

    base = ROOT / f"tune{e}"
    rows = [
        json.loads(line)
        for line in (base / "observations.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 8 and len({r["config_id"] for r in rows}) == 8
    assert len({r["context_id"] for r in rows}) == 1
    for r in rows:
        result = r["outcome"]
        assert result["status"] == "ok"
        assert result["median_ms"] == median(result["timings_ms"])
        assert len(result["metadata"]["relative_l2"]) == 5
        assert max(result["metadata"]["relative_l2"]) <= 0.005
    winner = load(base / "selected.json")
    assert winner == min(rows, key=lambda r: r["outcome"]["median_ms"])["config"]
    assert (winner["dy_tile"] == "64x64x128_stripe64") is striped
    for tile in ("64x64x256", "64x64x128_stripe64"):
        assert any(r["config"] == dict(winner, dy_tile=tile) for r in rows)
