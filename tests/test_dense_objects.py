"""Executable-key separation and independent replay checks for the D512 stack."""

import pytest

from benchmarks import report_dense_objects as report


def test_saved_operand_keys(monkeypatch):
    pytest.importorskip("cutlass")
    from cutlass import BFloat16, Uint8

    from rtx.kernels import _expert_cache as cache
    from rtx.kernels import mxfp8_saved as saved
    from rtx.kernels.mxfp8_vector_quad import VectorQuad

    def capture(signature, op, *args, options, enabled):
        assert signature[1] is op
        return cache._identity("target", signature, options) if enabled else None

    monkeypatch.setattr(cache, "compile_static", capture)
    # Bypass the in-process cache so the fake result cannot escape this test.
    key = saved._compile.__wrapped__
    pair = (BFloat16, Uint8)
    op = VectorQuad(8192, 512, 512)
    a = key(op, pair, 0)
    assert a and a == key(VectorQuad(8192, 512, 512), pair, 0)
    assert a != key(VectorQuad(8192, 512, 512, 2), pair, 0)
    assert a != key(op, pair[::-1], 0)
    assert a != key(op, pair[:1], 0)
    assert key(object(), pair, 0) is None


def test_gate_mode_and_abi(monkeypatch):
    pytest.importorskip("cutlass")
    from rtx.kernels import _expert_cache as cache
    from rtx.kernels import mxfp8_gemm, situ_eden

    def capture(signature, *args, options, capacity_default):
        assert capacity_default is True
        return cache._identity("target", signature, options)

    monkeypatch.setattr(cache, "compile_static", capture)
    monkeypatch.setattr(mxfp8_gemm, "multiprocessor_count", lambda: 170)

    def key(mode, **kw):
        return situ_eden.compile_fused.__wrapped__(8192, 2560, 512, mode, 16, **kw)

    assert (
        len(
            {
                key("gate_tma_row"),
                key("gate_fma_row"),
                key("gate_pairs_row"),
                key("gate_pairs_row", save_pre=False),
                key("gate_tma_row", experts=2),
                key("gate_tma_row", rotation_size=16),
            }
        )
        == 6
    )


def test_rebuild(tmp_path):
    out = tmp_path / "objects"
    out.mkdir()
    for opt in report.OPTS:
        for src in (
            report.ROOT / f"d512-{opt}.json",
            report.ROOT / "objects" / f"{opt}.json",
        ):
            (tmp_path / src.relative_to(report.ROOT)).symlink_to(src.resolve())
    profiles, timings = report.report(tmp_path)
    assert len(profiles) == len(timings) == 12
    for name in ("profiles.csv", "timings.csv"):
        assert (out / name).read_bytes() == (
            report.ROOT / "objects" / name
        ).read_bytes()


@pytest.mark.parametrize(
    "error",
    [
        "history",
        "graph",
        "timing",
        "untrusted",
        "retune",
        "missing",
        "alias",
        "validation",
        "digest",
        "stats",
        "load",
        "fill",
        "exclusive_time",
    ],
)
def test_invalid_evidence(error):
    logs = report.read(report.ROOT / "objects" / "muon.json")
    d = report.read(report.ROOT / "d512-muon.json")
    row = logs["warmRun.nv"]
    if error == "history":
        row["history"][1][0] += 1
    if error == "graph":
        row["fx_hits"] = 1
    if error == "timing":
        row["windows"][0][1] = 0
    if error == "untrusted":
        logs["hot.mx"]["operands"].append(["user", "External", False])
    if error == "retune":
        row["bindings"][0]["trials"] = 1
    if error == "missing":
        del logs["ref2Run.mx"]
    if error == "alias":
        row["pid"] = logs["hot.mx"]["pid"]
    if error == "validation":
        row["score"][0] += 1
    if error == "digest":
        row["history_digest"] = "0" * 64
    if error == "stats":
        row["stats"]["bypass"] = 1
    if error == "load":
        logs["hot.nv"]["calls"]["capacity_load"] += 1
    if error == "fill":
        logs["cold.nv"]["stats"]["hits"] = 0
    if error == "exclusive_time":
        logs["hot.nv"]["exclusive_ns"]["prepare"] += 1
    with pytest.raises(AssertionError):
        report.measure(logs, d, "muon")
