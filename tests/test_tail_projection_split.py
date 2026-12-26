"""Guard the split projection experiment and its fixed-weight factorial readout."""

import pytest
import torch

from benchmarks import profile_tail_split as profile
from benchmarks import report_tail_split as report
from benchmarks import tail_precision as study
from benchmarks import tail_projection_split as split


def test_split_does_not_mutate_original_recipe():
    baseline = dict(study.ARMS)
    values = []
    with split.experiment(), study.recipe():
        for arm in report.ARMS:
            m = study.job.tail.build(study.job.POLICIES[arm], 1, 713, device="cpu")
            att = m.layers[0].self_attn
            assert att.qk_norm is not None
            assert type(m.layers[0].mlp) is study.job.tail.MLP
            assert m.layers[0].mlp.precision == "nv"
            study.common(m, True)
            values.append(
                (
                    study.job.digest(m.parameters()),
                    m(torch.tensor([[1, 2, 3]])).detach(),
                )
            )
            study.common(m, False)
            assert m.layers[0].mlp.mode == "fixed"
            for module, nv in [
                (att.qkv_proj, arm in ("pre", "nv_qkv")),
                (att.out_proj, arm in ("pre", "nv_o")),
            ]:
                if nv:
                    assert type(module) is study.job.tail.Linear
                    assert module.precision == "nv" and not module.common
                else:
                    assert type(module) is study.layers.Projection
                    assert module.mode == "mx" and module.stack
    assert study.ARMS == baseline
    assert len({digest for digest, _ in values}) == 1
    assert all(y.equal(values[0][1]) for _, y in values)


def test_mask_swap_keeps_weights_and_restores_even_on_failure():
    model = study.build("mx", 1, 713, device="meta")
    att = model.layers[0].self_attn
    orig = att.qkv_proj, att.out_proj
    for mask in profile.MASKS:
        with pytest.raises(RuntimeError, match="probe"), profile.policy(model, mask):
            if mask[0] != mask[1]:
                assert att.qkv_proj.qk.weight is att.qkv_proj.v.weight is orig[0].weight
            else:
                assert att.qkv_proj.weight is orig[0].weight
            assert att.out_proj.weight is orig[1].weight
            raise RuntimeError("probe")
        assert (att.qkv_proj, att.out_proj) == orig


def test_fixed_effects_and_interactions():
    values = {}
    for m in profile.MASKS:
        a, b, c = [int(x == "n") for x in m]
        values[m] = 2 * a + 3 * b + 4 * c + 8 * a * b
    assert report.fixed_effects(values) == {
        "qk": 2,
        "v": 3,
        "out": 4,
        "qk_average": 6,
        "v_average": 7,
        "out_average": 4,
        "all": 17,
    }
    with pytest.raises(ValueError):
        report.fixed_effects({"mmm": 0})
    e = report.training_effects({"nv_situ": 2, "nv_o": 3, "nv_qkv": 4, "pre": 9})
    assert e == {
        "qkv": 2,
        "out": 1,
        "both": 7,
        "interaction": 4,
        "qkv_average": 4,
        "out_average": 3,
    }


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_mixed_readout_and_split_gradients():
    x = torch.randn(
        8, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    with split.experiment():
        models = {a: study.build(a, 1, 713) for a in report.ARMS}
    for a in split.SPLIT:
        model = models[a]
        for attr in ("qkv_proj", "out_proj"):
            mod = getattr(model.layers[0].self_attn, attr)
            base = "pre" if (attr == "qkv_proj") == (a == "nv_qkv") else "nv_situ"
            ref = getattr(models[base].layers[0].self_attn, attr)
            y = mod(x)
            dy = torch.randn_like(y)
            rng = torch.cuda.get_rng_state()
            actual = torch.autograd.grad(y, (x, mod.weight), dy)
            state = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(rng)
            gold = ref(x)
            expect = torch.autograd.grad(gold, (x, ref.weight), dy)
            assert state.equal(torch.cuda.get_rng_state())
            assert y.equal(gold)
            assert all(
                g.equal(t) and g.isfinite().all()
                for g, t in zip(actual, expect, strict=True)
            )
    with torch.no_grad():
        model = models["nv_situ"]
        layers = model.layers[0].self_attn
        mx = layers.qkv_proj(x)
        nv = models["pre"].layers[0].self_attn.qkv_proj(x)
        assert not nv.equal(mx)
        for mask in profile.MASKS:
            with profile.policy(model, mask):
                y = layers.qkv_proj(x)
                assert y[..., :1024].equal((nv if mask[0] == "n" else mx)[..., :1024])
                assert y[..., 1024:].equal((nv if mask[1] == "n" else mx)[..., 1024:])


def test_local_projection_reduction():
    x = torch.tensor([1.0, -1.0, 3.0])
    totals = profile.contribution(x, 2 * x).tolist()
    assert report.local_scores(totals) == {
        "cosine": 1.0,
        "gain": 2.0,
        "relative_rms": 1.0,
    }
    with pytest.raises(ValueError):
        list(report.summarize_local([]))
    with pytest.raises(ValueError):
        report.local_scores([1, 2, 1, float("nan")])
