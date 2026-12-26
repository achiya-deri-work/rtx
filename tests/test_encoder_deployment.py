"""Offline checks for data-ready setup and reuse, including corruption guards."""

import pytest

from benchmarks import report_encoder_deployment as report


def test_crossover():
    a = {"setup": 10.0, "seconds": 1488.0}
    b = {"setup": 15.0, "seconds": 744.0}
    assert report.crossover(a, b, 1) == 22
    assert report.crossover(a, b, 1.25) == 36
    assert report.crossover(b, a, 1) is None
    assert report.crossover(a, b, 2) is None
    assert report.crossover(a, dict(b, setup=9), 1) == 12


def test_rebuild(tmp_path):
    for src in report.ROOT.glob("*.json"):
        (tmp_path / src.name).symlink_to(src.resolve())
    rows = report.report(tmp_path)
    assert len(rows) == 14
    assert len(report.profiles(tmp_path)) == 6
    for name in ("budgets.csv", "timings.csv", "startup.csv"):
        assert (tmp_path / name).read_bytes() == (report.ROOT / name).read_bytes()
    for r in rows:
        for k in ("mx", "nv"):
            assert r[k + "_1500_s"] > r[k + "_setup_s"]
        for k, threshold in (("parity_updates", 1), ("target_updates", 1.25)):
            n = r[k]
            if n is None:
                assert r["steady"] <= threshold
                continue

            def ratio(i, r=r):
                def time(prefix):
                    setup = r[prefix + "_setup_s"]
                    return setup + (r[prefix + "_1500_s"] - setup) * (i - 12) / 1488

                return time("mx") / time("nv")

            assert ratio(n) >= threshold and (n == 12 or ratio(n - 1) < threshold)


@pytest.mark.parametrize(
    "error",
    [
        "writer",
        "winner",
        "retune",
        "truncated",
        "timing",
        "history",
        "device",
        "alias",
        "warmup",
        "clock",
        "omitted",
        "nonfinite",
        "score",
        "hash",
        "stale",
        "setup",
        "seed",
        "source",
    ],
)
def test_deployment_rejects(error):
    d = report.read(report.ROOT / "e128-adamw.json")
    live = d["live"]["nv"]
    if error == "writer":
        live["writer"]["hit"] = True
    elif error == "winner":
        live["publication"]["plan"]["publication"] = "per_bank"
    elif error == "retune":
        live["bindings"][0][-1] = 1
    elif error == "truncated":
        live["windows"].pop()
    elif error == "timing":
        live["windows"][0]["seconds"] += 10
    elif error == "history":
        live["history"][100][2] *= 0.99
    elif error == "device":
        live["device"] = "other"
    elif error == "alias":
        live["pid"] = d["live"]["mx"]["pid"]
    elif error == "warmup":
        live["windows"][0]["step"] = 93
    elif error == "clock":
        live["seconds"] = 0
    elif error == "omitted":
        del d["setup"]["publication"]
    elif error == "nonfinite":
        live["windows"][0]["gpu_ms"] = float("nan")
    elif error == "score":
        live["score"][0] += 0.01
    elif error == "hash":
        live["data"] = "wrong"
    elif error == "stale":
        d["nv"]["qkv_b"]["context"] = "old"
    elif error == "setup":
        live["startup"] = 0
    elif error == "seed":
        live["seed"] = 743
    elif error == "source":
        live["commission_source"] = "old"
    with pytest.raises(AssertionError):
        report.verify(d, 768, "adamw")


@pytest.mark.parametrize(
    "error", ["binding", "trials", "config", "phase", "score", "mx"]
)
def test_dense_rejects(error):
    d = report.read(report.ROOT / "d1024-muon.json")
    if error == "binding":
        d["live"]["nv"]["bindings"].pop()
    elif error == "trials":
        d["live"]["nv"]["bindings"][2]["trials"] = 1
    elif error == "config":
        d["live"]["nv"]["bindings"][0]["plan"]["dx"] = "wrong"
    elif error == "phase":
        d["live"]["nv"]["bindings"][1]["phases"]["bf16"]["forward"] = 0
    elif error == "score":
        d["mx"]["situ"]["rows"][0]["scores"][0][0] = 0
    elif error == "mx":
        d["live"]["mx"]["bindings"]["qkv"]["plan"]["idx"] = 9
    with pytest.raises((AssertionError, ValueError)):
        report.verify_dense(d, 1024)


def test_profile_rejects_wrong_replay():
    d = report.read(report.ROOT / "e128-adamw.json")
    record = report.read(report.ROOT / "e128-adamw-nv.startup.json")
    record["steps"][8]["step"] = 10
    with pytest.raises(AssertionError):
        report.profile_row(d, record, 768, "adamw", "nv")


def test_compiler_provenance(tmp_path):
    from benchmarks import report_dense_compiler as compiler

    for src in report.ROOT.glob("*.json"):
        (tmp_path / src.name).symlink_to(src.resolve())
    assert len(compiler.report(tmp_path)) == 8
    assert (tmp_path / "compiler.csv").read_bytes() == (
        report.ROOT / "compiler.csv"
    ).read_bytes()
    d = report.read(report.ROOT / "d512-adamw.json")
    record = report.read(report.ROOT / "compiler-adamw.json")["nv.fx-reload"]
    record["stats"]["inductor"]["fxgraph_cache_hit"] = 1
    with pytest.raises(AssertionError):
        compiler.verify_stage(d, record, "nv", "reload")
    record["stats"]["inductor"]["fxgraph_cache_hit"] = 2
    record["history_digest"] = "00" * 32
    with pytest.raises(AssertionError):
        compiler.verify_stage(d, record, "nv", "reload")
