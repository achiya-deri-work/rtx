"""Per-matrix normalization and guardrails for the paired study."""

import pytest
import torch

from benchmarks import report_situ_muon_exact as audit

study = audit.study


@pytest.mark.parametrize("down", [False, True])
def test_explicit_rms(down):
    shape = (32, 512, 128) if down else (64, 128, 512)
    x = torch.ones(shape, dtype=torch.bfloat16)
    x[:, ::4, ::4] = -2
    x.mul_(torch.arange(len(x)).view(-1, 1, 1))
    actual = study.normalized(x)
    assert torch.equal(actual[0], torch.zeros_like(actual[0]))
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual[1:].square().mean((1, 2)).sqrt(), torch.full((len(x) - 1,), 0.2)
    )
    torch.testing.assert_close(actual[1:], actual[1].expand_as(actual[1:]))


@pytest.mark.parametrize(
    "field", ["seed", "data", "probe", "init", "missing", "rng", "repeat"]
)
def test_reject_bad_run(field):
    a = audit.load(audit.ROOT / "8192/731.json")
    b = audit.load(study.parent.ROOT / "8192/731.json")
    if field == "seed":
        a["seed"] += 1
    elif field == "data":
        a["hashes"].reverse()
    elif field == "probe":
        a["probes"]["mx"][1] = 5e-5
    elif field == "init":
        a["selected"]["history"][0][-1] += 0.001
    elif field == "missing":
        a["mx"]["records"].pop()
    elif field == "rng":
        a["selected"]["records"][1]["rng"] = "bad"
    else:
        a["mx"] = b["mx"]
    with pytest.raises(AssertionError):
        list(audit.scores(8192, 731, a, b, False))


def test_exact_audit(tmp_path):
    for t in ("4096", "8192"):
        (tmp_path / t).symlink_to((audit.ROOT / t).resolve(), target_is_directory=True)
    from benchmarks import plot_situ_muon_exact

    summary = audit.report(tmp_path)
    plot_situ_muon_exact.render(tmp_path)
    assert len(summary) == 144
    for f in ("summary.csv", "scores.csv", "index.html"):
        assert (tmp_path / f).read_bytes() == (audit.ROOT / f).read_bytes()
    y = {
        r["effect"]: r["mean"]
        for r in summary
        if r["metric"] == "loss"
        and r["view"] == "native"
        and r["tokens"] == 8192
        and r["start"] == 800
    }
    assert y["gap_change"] == pytest.approx(y["nv_change"] - y["mx_change"])
    assert y["gap_change"] == pytest.approx(y["exact_gap"] - y["shape_gap"])
