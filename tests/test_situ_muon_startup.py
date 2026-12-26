"""Validate the one-step intervention, its replay and seed-paired scores."""

import pytest

from benchmarks import report_situ_muon_startup as audit

root = audit.study.ROOT


def first():
    d = audit.load(root / "8192/selected_731.json")
    ref = audit.load(audit.exact.ROOT / "8192/731.json")
    return d, ref


@pytest.mark.parametrize("field", ("source", "tokens", "device", "plan"))
def test_setup(field):
    meta = audit.load(root / "8192/setup.json")
    if field == "source":
        meta["sources"]["extra"] = {}
    elif field == "tokens":
        meta["tokens"] = 4096
    elif field == "device":
        meta["device"] = "unknown"
    elif field == "plan":
        meta["plans"].reverse()
        meta["plans"][0] = "other"
    with pytest.raises(AssertionError):
        audit.setup(meta, 8192)


@pytest.mark.parametrize(
    "field",
    (
        "step",
        "mode",
        "seed",
        "init",
        "order",
        "replay",
        "norm",
        "nonfinite",
        "rng",
        "state",
        "history",
        "early",
        "stale",
        "missing",
        "iteration",
        "restart",
        "count",
        "rms",
        "gradient",
        "moment",
        "first",
        "unchanged",
    ),
)
def test_invalid_run(field):
    d, ref = first()
    r = d["trial"]
    checks = d["startup"]["checks"]
    a, b = checks[3]
    if field == "step":
        r["records"][2]["step"] += 1
    elif field == "mode":
        d["mode"] = "mx"
    elif field == "seed":
        d["seed"] += 1
    elif field == "init":
        r["init"] = "x"
    elif field == "order":
        d["hashes"].reverse()
    elif field == "replay":
        d["control"]["history"][-1][0] += 1e-5
    elif field == "norm":
        r["history"][0][-1] += 1e-7
    elif field == "nonfinite":
        d["five"]["early"]["1"]["native"][0] = float("nan")
    elif field == "rng":
        r["records"][3]["rng"] = "x"
    elif field == "state":
        r["records"][0]["state"] = ref["selected"]["records"][0]["state"]
    elif field == "history":
        r["history"].pop()
    elif field == "early":
        del d["startup"]["early"]["10"]
    elif field == "stale":
        b["before"] = a["before"]
    elif field == "missing":
        checks.pop()
    elif field == "iteration":
        a["iterations"] = 5
    elif field == "restart":
        b["iterations"] = 3
    elif field == "count":
        a["rms"][0] = 64
    elif field == "rms":
        b["rms"][2] *= 1.01
    elif field == "gradient":
        a["grads"] = b["grads"]
    elif field == "moment":
        a["moment"] = b["moment"]
    elif field == "first":
        a["before"] = b["before"]
    elif field == "unchanged":
        a["after"] = b["before"] = d["five"]["checks"][3][0]["after"]
    with pytest.raises(AssertionError):
        list(audit.scores(d, ref, 8192, 731, "selected"))


def test_training_windows():
    d, ref = first()
    rows = list(audit.training_windows(8192, 731, "selected", d, ref))
    assert [i for r in rows for i in range(r["first"], r["last"] + 1)] == list(
        range(2, 1001)
    )
    assert (
        rows[0]["loss_change"]
        == d["trial"]["history"][1][0] - ref["selected"]["history"][1][0]
    )


def test_rebuild(tmp_path):
    from benchmarks import plot_situ_muon_startup as plot

    for t in ("4096", "8192"):
        (tmp_path / t).symlink_to((root / t).resolve(), target_is_directory=True)
    summary = audit.report(tmp_path)
    assert len(summary) == 2 * 2 * 2 * 5 * 9
    d, ref = first()
    for window in ("1", "10", "100", "late", "1000"):
        stats = {
            r["effect"]: r
            for r in summary
            if r["tokens"] == 8192
            and r["view"] == "native"
            and r["metric"] == "loss"
            and r["window"] == window
        }
        for k in ("mean", "s731", "s732", "s733"):
            assert stats["gap_change"][k] == pytest.approx(
                stats["nv_change"][k] - stats["mx_change"][k]
            )
        if window == "late":
            delta = (
                sum(
                    a["native"][0] - b["native"][0]
                    for a, b in zip(
                        d["trial"]["records"][-3:],
                        ref["selected"]["records"][-3:],
                        strict=True,
                    )
                )
                / 3
            )
            assert stats["nv_change"]["s731"] == pytest.approx(delta)
        if window in ("1", "10"):
            delta = (
                d["startup"]["early"][window]["native"][0]
                - d["five"]["early"][window]["native"][0]
            )
            assert stats["nv_change"]["s731"] == pytest.approx(delta)
    plot.render(tmp_path)
    for name in (
        "scores.csv",
        "summary.csv",
        "updates.csv",
        "training.csv",
        "index.html",
    ):
        assert (root / name).read_bytes() == (tmp_path / name).read_bytes()
