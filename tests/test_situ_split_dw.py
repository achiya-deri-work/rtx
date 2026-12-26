"""Split-K weight gradient ownership and rounding boundaries."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_nvfp4_packed_gemm import decode, native_scales
from rtx.experimental_situ_eden import _pack, _product


@gpu
@pytest.mark.parametrize(
    "mode", ["128x128_split4", "64x128_split2", "64x64_split8", "128x128_split16"]
)
def test_partial_products(mode):
    torch.manual_seed(641)

    def operand(rows):
        x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
        x[::11] = 0
        x[:, 1024:2048] *= -3
        return _pack(x, torch.ones(rows, device=x.device))

    a, b = operand(384), operand(512)
    ref = decode(*a) @ decode(*b).T
    args = (
        a[0],
        b[0],
        native_scales(a[1]).view_as(a[1]),
        native_scales(b[1]).view_as(b[1]),
        torch.cat((a[2], b[2])),
        [],
    )
    for tile in ("64x64", mode):
        out = _product(*args, tile, 16)[0]
        err = (out.float() - ref).norm() / ref.norm()
        assert err < 0.003


def test_split_is_opt_in():
    from rtx.autotune.situ_eden import _search_space
    from rtx.experimental_situ_eden import _SPLIT_DW, SiTUSchedule, situ_eden

    def space(tokens, split):
        return _search_space(
            tokens, 512, 512, 512, 170, True, rotation_size=16, allow_split_k=split
        )

    original, axes, _ = space(32768, False)
    for key in ("gu_dw_tile", "down_dw_tile"):
        assert not set(axes[key]).intersection(_SPLIT_DW)
        assert getattr(original, key) not in _SPLIT_DW
    plan, axes, update = space(32768, True)
    assert plan.down_dw_tile == "128x128_split8" and plan.gu_dw_tile == "128x128_split4"
    control = update(plan, "bundle", "small_dw")
    assert control == update(
        update(plan, "gu_dw_tile", "64x64"), "down_dw_tile", "64x64"
    )
    assert update(control, "bundle", "split_dw") == plan
    _, axes, _ = space(768, True)
    assert set(axes["gu_dw_tile"]).intersection(_SPLIT_DW) == {
        key for key, (_, s) in _SPLIT_DW.items() if s == 2
    }
    with pytest.raises(ValueError, match="dW tile"):
        SiTUSchedule(down_dw_tile="128x128_split3")

    def bf(m, n):
        return torch.empty((m, n), device="meta", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="split-K"):
        situ_eden(
            bf(768, 512), bf(1024, 512), bf(512, 512), schedule=plan, rotation_size=16
        )


@gpu
def test_tuning_cache(tmp_path, monkeypatch):
    from benchmarks.compare_situ_mx import inputs
    from rtx.autotune import situ_eden as tune

    args, *_ = inputs((8192, 512, 512))
    kw = {
        "output_dir": tmp_path,
        "batch_draws": True,
        "rotation_size": 16,
        "max_trials": 1,
    }
    rng = torch.cuda.get_rng_state()
    base = tune.tune_situ_eden(*args, **kw)
    trial = tune.tune_situ_eden(*args, allow_split_k=True, **kw)
    assert base.evaluated_trials == trial.evaluated_trials == 1
    assert "_split" not in base.config.down_dw_tile
    assert "_split" in trial.config.down_dw_tile

    def unexpected(*a, **kw):
        pytest.fail("Reload executed a candidate")

    monkeypatch.setattr(tune, "situ_eden", unexpected)
    for split, result in ((False, base), (True, trial)):
        hit = tune.tune_situ_eden(*args, allow_split_k=split, **kw)
        assert hit.evaluated_trials == 0 and hit.config == result.config
    assert torch.equal(rng, torch.cuda.get_rng_state())


@gpu
def test_tuning_bindings(tmp_path, monkeypatch):
    import rtx
    from benchmarks.compare_situ_mx import inputs
    from rtx.experimental_eden_layers import EdenSiTU
    from rtx.moe import BalancedMoE

    (x, g, d), *_ = inputs((8192, 512, 512))
    layer = EdenSiTU(torch.nn.Parameter(g), torch.nn.Parameter(d), allow_split_k=True)
    budget = rtx.AutotunePolicy.preset("quick", max_trials=1, max_seconds=60)
    layer.autotune_(x, tuning_policy=budget, output_dir=tmp_path)
    plan = layer.tuning_result(x).config
    assert "_split" in plan.down_dw_tile
    model = BalancedMoE(
        512,
        32,
        128,
        top_k=4,
        shared_hidden_features=512,
        autotune="off",
        backend="nvfp4_situ_eden",
        situ_shared_rotation_size=16,
        device="cuda",
    )
    # Isolate the shared tuner. Routed plan selection is independent.
    monkeypatch.setattr(model, "autotune_experts_", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="allow_shared_split_k"):
        model.autotune_(x, allow_shared_split_k=True, phase="forward")
    model.autotune_(
        x, allow_shared_split_k=True, tuning_policy=budget, output_dir=tmp_path
    )
    assert model._situ_shared_plans[x.device, 8192, 16] == plan


@gpu
def test_split_replay_non_aliasing():
    from dataclasses import replace

    from benchmarks.compare_situ_mx import inputs
    from rtx.experimental_situ_eden import situ_eden
    from rtx.experimental_situ_moe import SHARED_SCHEDULE

    # At 2048 tokens, each of the 16 planes gets exactly one K128 tile.
    a, _, _, dy = inputs((2048, 512, 512))
    b = [p.detach().clone().requires_grad_() for p in a]
    plan = replace(
        SHARED_SCHEDULE, down_dw_tile="128x128_split16", gu_dw_tile="64x128_split4"
    )

    def run(schedule):
        y, z = (situ_eden(*p, schedule=schedule, rotation_size=16) for p in (a, b))
        return (y, z, *torch.autograd.grad(z, b, dy), *torch.autograd.grad(y, a, dy))

    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(3):
            run(plan)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = run(plan)
        for seed in (678, 679):
            torch.manual_seed(seed)
            with torch.no_grad():
                a[0].normal_()
                b[0].normal_()
                b[0][1::3] = 0
            state = torch.cuda.get_rng_state()
            expected = run(SHARED_SCHEDULE)
            end = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(state)
            graph.replay()
            assert torch.equal(end, torch.cuda.get_rng_state())
            for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
                if i in (0, 1, 2, 5):
                    assert torch.equal(x, y)
                else:
                    assert (x.float() - y.float()).norm() < 0.005 * y.float().norm()
