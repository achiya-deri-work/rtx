"""Validate matched windows, peak tracking, and shared input preparation."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import compare_situ_packed_decoder as packed
from benchmarks.report_situ_lag import validate_range
from rtx.experimental_situ_step import _bank_peaks, _published_grid


@pytest.mark.parametrize("reverse", [False, True])
def test_situ_interleave(reverse):
    for group, order in enumerate(packed.job.ORDERS):
        if reverse:
            order = order.translate(str.maketrans("AB", "BA"))
        keys = list(packed.sequence(group, order, reverse))
        assert len(keys) == 12
        for control in ("fresh", "mx"):
            assert (
                "".join(
                    "A" if k == control else "B"
                    for k in keys
                    if k in (control, "delayed")
                )
                == order
            )
        a = [k for k in keys if k != "delayed"]
        assert a.count("mx") == a.count("fresh") == 4
        assert a[:4] == a[4:] == a[:2] + a[1::-1]


def test_peak_growth_audit():
    one = [1.0] * 8
    two = [2.0] * 8
    d = {
        "fixed": [{"step": 100}],
        "budget": [{"step": 123}],
        "telemetry": [[100, one, two, one], [123, two, two, two.copy()]],
    }
    assert validate_range(d) == 2
    for bad in (float("nan"), 1.5, 2.34):
        d["telemetry"][1][3][-1] = bad
        with pytest.raises(AssertionError):
            validate_range(d)


@gpu
def test_packed_shared_scatter():
    torch.manual_seed(311)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x, sg, sd = rand(32768, 768), rand(1024, 768), rand(768, 512)
    x[1].zero_()
    gu, down = rand(128, 256, 768), rand(128, 768, 128)
    inverse = torch.randperm(32768 * 4, device="cuda").view(-1, 4)
    pg, pd = packed.job.summaries((gu, down))
    r, ones, f, df = _bank_peaks(x, sg, sd, pg, pd, 128, True)
    grid = _published_grid(x, gu, down, r, f, inverse, 128, 128, True, True)
    actual = packed.adapter.prepare(x, sg, sd, inverse, f[1:2].clone(), f[3:4].clone())
    for a, b in zip(actual, [r, ones, f, df, *grid[8:]], strict=True):
        assert (a.dtype, a.shape) == (b.dtype, b.shape)
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("opt", ["adamw", "muon"])
def test_packed_model_series(opt):
    from benchmarks import report_situ_packed_decoder as scores

    d = scores.load(packed.ROOT / f"{opt}711.json")
    refs = {k: scores.load(p) for k, p in packed.paths(opt, 711).items()}
    scores.audit_series(d, refs)
    r = scores.timing(d, "wall_ms", "mx")
    assert 32768000 / r["delayed_targets_s"] == pytest.approx(
        sum(v["wall_ms"] for v in d["rows"] if v["key"] == "delayed") / 16
    )
    d["rows"][0]["step"] += 100
    with pytest.raises(AssertionError):
        scores.audit_series(d, refs)
    d["rows"][0]["step"] -= 100
    d["history"]["delayed"][1700][2] += 1
    with pytest.raises(AssertionError):
        scores.audit_series(d, refs)
