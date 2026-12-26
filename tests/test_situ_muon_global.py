"""Check the shared scale and the paired control against damaged measurements."""

import pytest
import torch

from benchmarks import report_situ_muon_global as audit

study = audit.study


def test_element_weighted_shared_rms():
    gu = torch.tensor([[[0.0, 1.0]], [[-2.0, -4.0]]], dtype=torch.bfloat16)
    down = torch.tensor([[[3.0], [5.0]]], dtype=torch.bfloat16)
    scale = study.shared_scale([gu, down])
    d = torch.cat([x.float().flatten() for x in (gu, down)])
    assert scale.dtype == torch.float32
    assert (d * scale).square().mean().sqrt().item() == pytest.approx(0.2)
    assert (d * scale)[3] == -4 * (d * scale)[1]
    z = torch.zeros_like(gu)
    assert torch.equal(z.float() * study.shared_scale([z]), z.float())


@pytest.mark.parametrize(
    "field", ["equal", "missing", "shift", "data", "state", "rng", "init", "nan"]
)
def test_reject_bad_run(field):
    a = audit.load(study.ROOT / "8192/731.json")
    b = audit.load(audit.prior.ROOT / "8192/731.json")
    if field == "equal":
        a["probes"]["mx"]["10"] = [6e-5] * 576
    elif field == "missing":
        a["probes"]["selected"]["500"].pop()
    elif field == "shift":
        a["probes"]["mx"]["1"][1] += 0.0001
    elif field == "state":
        a["selected"] = b["selected"]
    elif field == "rng":
        a["mx"]["records"][1]["rng"] = "wrong"
    elif field == "data":
        a["hashes"].reverse()
    elif field == "init":
        a["selected"]["init"] = "changed"
    else:
        a["mx"]["history"][-1][0] = float("nan")
    with pytest.raises(AssertionError):
        list(audit.scores(8192, 731, a, b, []))


def test_probe_order():
    probes = {
        str(s): ([5e-5, 6e-5] * 32 + [(3 * 6**2 - 5**2 - 6**2) ** 0.5 * 1e-5] * 32) * 6
        for s in study.exact.study.STEPS
    }
    row = next(audit.check_probes(probes, 4096, 731, "nv"))
    assert row["gate"] == pytest.approx(5e-5)
    assert row["up"] == pytest.approx(6e-5)
    assert row["down"] == pytest.approx(47**0.5 * 1e-5)


def test_global_audit(tmp_path):
    from benchmarks import plot_situ_muon_global

    for pool in ("4096", "8192"):
        (tmp_path / pool).symlink_to(
            (audit.ROOT / pool).resolve(), target_is_directory=True
        )
    summary = audit.report(tmp_path)
    plot_situ_muon_global.render(tmp_path)
    for name in ("summary.csv", "scores.csv", "probes.csv", "index.html"):
        assert (tmp_path / name).read_bytes() == (audit.ROOT / name).read_bytes()
    assert len(summary) == 288
    for key in ("mean", "seed731", "seed732", "seed733"):
        y = {
            r["effect"]: r[key]
            for r in summary
            if r["tokens"] == 8192
            and r["metric"] == "loss"
            and r["view"] == "native"
            and r["start"] == 800
        }
        for p in ("nv", "mx", "gap"):
            assert y[p + "_exact_minus_shape"] == pytest.approx(
                y[p + "_exact_minus_global"] + y[p + "_global_minus_shape"]
            )
        assert y["gap_exact_minus_global"] == pytest.approx(
            y["nv_exact_minus_global"] - y["mx_exact_minus_global"]
        )


def test_first_step_scale_preserves_relative_magnitudes():
    data = audit.load(study.ROOT / "8192/731.json")
    original = dict(audit.shape_steps(8192, "mx"))
    probes = data["probes"]["mx"]
    first = next(audit.check_probes(probes, 8192, 731, "mx", original))
    assert first["target_over_shape_rms"] == pytest.approx(2.923, abs=0.001)
    assert 0 < first["cosine_if_equalized"] < 1
    # Swapping the smallest and largest leaves the aggregate intact.
    v = probes["1"]
    i, j = v.index(min(v)), v.index(max(v))
    v[i], v[j] = v[j], v[i]
    with pytest.raises(AssertionError):
        next(audit.check_probes(probes, 8192, 731, "mx", original))
