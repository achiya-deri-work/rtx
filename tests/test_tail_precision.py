"""Guard precision identity, common readout and margin calculations."""

import pytest
import torch

from benchmarks import report_tail_precision as report
from benchmarks import tail_precision as study
from benchmarks.muon_mixed_forward import mx
from rtx.experimental_mxfp8_glu import saved_situ


@pytest.mark.parametrize("arm", study.ARMS)
def test_restores_real_precision(arm):
    expected_proj, expected_situ = study.ARMS[arm]
    with study.recipe():
        model = study.job.tail.build(study.job.POLICIES[arm], 2, 713, device="meta")
        for common in (False, True, False):
            study.common(model, common)
            for b in model.layers:
                assert b.self_attn.qk_norm is not None
                for proj in (b.self_attn.qkv_proj, b.self_attn.out_proj):
                    if expected_proj == "mx":
                        assert type(proj) is study.layers.Projection
                        assert proj.stack and proj.mode == ("bf16" if common else "mx")
                    else:
                        assert isinstance(proj, study.job.tail.Linear)
                        assert proj.precision == "nv" and proj.common == common
                assert b.mlp.mode == (
                    "bf16" if common else "mx" if expected_situ == "mx" else "fixed"
                )
                assert isinstance(b.mlp, study.job.tail.MLP) == (expected_situ == "nv")


def test_shared_initial_state():
    expected = None
    for arm in study.ARMS:
        model = study.build(arm, 1, 716, device="cpu")
        study.common(model, True)
        values = (
            study.job.digest(model.parameters()),
            model(torch.tensor([[5, 3, 2]])).detach(),
        )
        if expected is None:
            expected = values
        assert values[0] == expected[0]
        assert torch.equal(values[1], expected[1])


def test_estimate_uses_five_prior_measurements():
    r = {
        "records": [
            {key: {"loss": i, "accuracy": -i} for key in ("native", "common")}
            for i in range(31)
        ]
    }
    assert report.window(r, 3000)["native_loss"] == 28
    assert report.window(r, 2825)["common_accuracy"] == -26.25
    with pytest.raises(ValueError):
        report.window(r, 3001)


def test_uncertainty_survives_small_means():
    margins = {"loss": 0.001, "accuracy": 0.001, "t95_3df": 2.353363}
    v = report.bounds(
        [
            {"native_loss": a, "native_accuracy": 0.0}
            for a in [-0.002, -0.002, 0.002, 0.002]
        ],
        margins,
    )
    assert not v["pass_loss"] and v["pass_accuracy"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_mx_backward_is_mx():
    m = study.build("mx", 1, 713)
    study.common(m, True)
    study.common(m, False)
    b = m.layers[0]
    gu = b.mlp.source.gate_up_proj.weight
    down = b.mlp.source.down_proj.weight
    x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def verify(y, reference, params):
        dy = torch.randn_like(y)
        assert torch.equal(y, reference)
        actual = torch.autograd.grad(y, params, dy)
        expected = torch.autograd.grad(reference, params, dy)
        assert all(
            torch.equal(a, e) and a.isfinite().all()
            for a, e in zip(actual, expected, strict=True)
        )

    for proj in [b.self_attn.qkv_proj, b.self_attn.out_proj]:
        verify(
            proj(x.view(8, 512, 512)).flatten(0, 1),
            mx(x, proj.weight),
            (x, proj.weight),
        )
    verify(b.mlp(x), saved_situ(x, gu, down), (x, gu, down))


def test_projection_and_situ_effects_include_order_dependence():
    from benchmarks.report_tail_cross import decompose

    d = decompose({"mx": 1.0, "pre": 1.03, "nv_proj": 1.02, "nv_situ": 1.015})
    assert d["interaction"] == pytest.approx(-0.005)
    assert d["projection_average"] == pytest.approx(0.0175)
    assert d["situ_average"] == pytest.approx(0.0125)
    assert d["projection_average"] + d["situ_average"] == pytest.approx(d["both"])


def test_warmup_switch_preserves_weight_identity_and_bf16_readout():
    from benchmarks.tail_mx_warmup import to_nv

    model = study.build("mx", 2, 714, device="cpu")
    params = dict(model.named_parameters())
    ids = torch.tensor([[1, 2, 3, 4]])
    study.common(model, True)
    expected = model(ids).detach()
    study.common(model, False)
    to_nv(model)
    assert all(params[k] is w for k, w in model.named_parameters())
    assert all(isinstance(layer.mlp, study.job.tail.MLP) for layer in model.layers)
    study.common(model, True)
    assert model(ids).detach().equal(expected)
    study.common(model, False)
    with pytest.raises(ValueError, match="Expected full MXFP8"):
        to_nv(model)


def test_hybrid_budget_charges_mx_only_through_warmup():
    from benchmarks.report_tail_warmup import equal_budget, time_at

    assert time_at(200, 30, 25) == 6.0
    assert time_at(300, 30, 25) == 9.0
    assert time_at(3000, 30, 25) == 76.5
    assert equal_budget(200, 30, 25, 30) == (6.0, 200, 200)
    assert equal_budget(3000, 30, 25, 30) == (76.5, 3000, 2550)
    assert equal_budget(3000, 30, 25, 25) == (75.0, 2940, 3000)
