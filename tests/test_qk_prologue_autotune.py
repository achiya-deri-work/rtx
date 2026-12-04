from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from rtx.autotune import qk_prologue as autotune
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.legacy import DeviceFingerprint
from rtx.autotune.outcomes import TrialOutcome


def test_qk_prologue_persistent_reuse_and_refinement(tmp_path, monkeypatch):
    fingerprint = DeviceFingerprint(
        0, "test", (12, 0), 1, 1, "test-device", "test-torch", "test-cuda",
        None, None, "test-python", "test-platform",
    )
    monkeypatch.setattr(autotune, "_device_identity", lambda device: (fingerprint, {}))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    calls = []

    def evaluate(config):
        calls.append(config)
        cost = 1.0 / (len(calls) + 1)
        return TrialOutcome("ok", median_ms=cost, timings_ms=[cost], max_abs_error=0.)

    monkeypatch.setattr(autotune, "_make_evaluator", lambda *args: evaluate)
    x = torch.ones((9, 2, 64), dtype=torch.bfloat16)
    affine = torch.ones(64).expand(2, 64)
    sin, cos = torch.zeros(1).expand(9, 32), torch.ones(1).expand(9, 32)
    reuse = AutotunePolicy.preset("quick", max_trials=2, confirmation_repeats=0)

    def select(policy, *, mx=False):
        return autotune.select_config(x, affine, sin, cos, 1e-6, mx, policy, cache_dir=tmp_path)

    assert select(False) == autotune.DEFAULT_CONFIG
    assert calls == []
    winner = select(reuse)
    assert winner == calls[-1] and len(calls) == 2
    assert len(list(tmp_path.glob("runtime_winners/qk_prologue/*/*.json"))) == 1

    autotune._SELECTIONS.clear()
    expanded = replace(reuse, forward_trials=4)
    assert select(expanded) == winner
    assert len(calls) == 2

    refined = replace(expanded, cache_behavior="refine")
    upgraded = select(refined)
    assert upgraded == calls[-1] and len(set(calls)) == 4
    capturing = True
    assert select(refined) == upgraded
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        select(refined, mx=True)
    assert len(calls) == 4


def test_qk_prologue_oracle_covers_tail_with_broadcast_inputs():
    x = torch.arange(67 * 2 * 128, dtype=torch.float32).reshape(67, 2, 128)[..., ::2]
    affine = torch.linspace(0.5, 1.5, 64).expand(2, 64)
    sin, cos = torch.ones(1).expand(67, 32), torch.zeros(1).expand(67, 32)
    eps = 1e-6
    indices, rotated, rstd = autotune._reference(x, affine, sin, cos, eps)
    assert indices.shape == (32,) and indices[-1] == x.shape[0] - 1
    full_rstd = (x.square().mean(-1) + eps).rsqrt()
    left, right = (x * full_rstd.unsqueeze(-1) * affine).chunk(2, -1)
    payload = torch.cat((-right, left), dim=-1)
    scales = torch.empty(0, dtype=torch.uint8)
    assert autotune._check_outputs((payload, scales, full_rstd), indices, rotated, rstd, False) == 0.
    payload[-1].zero_()
    with pytest.raises(AssertionError):
        autotune._check_outputs((payload, scales, full_rstd), indices, rotated, rstd, False)


def test_qk_prologue_backward_cache_keys_include_state_mask_dtype_and_its_own_budget(tmp_path, monkeypatch):
    fingerprint = DeviceFingerprint(
        0, "test", (12, 0), 1, 1, "test-device", "test-torch", "test-cuda",
        None, None, "test-python", "test-platform",
    )
    monkeypatch.setattr(autotune, "_device_identity", lambda device: (fingerprint, {}))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []

    def evaluate(config):
        calls.append(config)
        cost = 1.0 / (len(calls) + 1)
        return TrialOutcome("ok", median_ms=cost, timings_ms=[cost], max_abs_error=0.)

    monkeypatch.setattr(autotune, "_make_backward_evaluator", lambda *args: evaluate)
    dy = torch.ones(9, 2, 64)
    x = dy.bfloat16()
    affine = torch.ones(64).expand(2, 64)
    sin, cos = torch.zeros(1).expand(9, 32), torch.ones(1).expand(9, 32)
    rstd = torch.ones(9, 2)
    payload = dy.to(torch.float8_e4m3fn)
    scales = torch.full((9, 2, 2), 127, dtype=torch.uint8)
    policy = AutotunePolicy.preset("quick", forward_trials=1, backward_trials=2, confirmation_repeats=0)

    def select(source, mask, dtype):
        return autotune.select_backward_config(
            dy, source, affine, sin, cos, rstd, payload, scales, mask, policy,
            input_dtype=dtype, cache_dir=tmp_path,
        )

    winner = select(None, 3, torch.bfloat16)
    assert calls == [autotune.DEFAULT_BACKWARD_CONFIG, winner]
    autotune._SELECTIONS.clear()
    assert select(None, 3, torch.bfloat16) == winner
    assert len(calls) == 2

    select(x, 3, torch.bfloat16)
    select(None, 1, torch.bfloat16)
    select(None, 3, torch.float16)
    assert len(calls) == 8
    assert len(list(tmp_path.glob("runtime_winners/qk_prologue_backward/*/*.json"))) == 4
    monkeypatch.setattr(autotune, "_make_evaluator", lambda *args: evaluate)
    assert autotune.select_config(x, affine, sin, cos, 1e-6, True, policy, cache_dir=tmp_path) == autotune.DEFAULT_CONFIG
    assert len(calls) == 9
    assert len(list(tmp_path.glob("runtime_winners/qk_prologue/*/*.json"))) == 1


@pytest.mark.parametrize("state", ["dense", "mxfp8_input", "mxfp8_output"])
def test_qk_prologue_backward_oracle_matches_dense_autograd_for_exact_mx_state(state):
    rng = torch.Generator().manual_seed(7)
    x = torch.randint(0, 2, (67, 5, 128), generator=rng).bfloat16().mul(2).sub(1)
    x = x[..., ::2].requires_grad_()
    affine = torch.ones(5, 64, requires_grad=True)
    sin = torch.zeros(67, 32, requires_grad=True)
    cos = torch.ones(67, 32, requires_grad=True)
    dy = torch.randn(x.shape, generator=rng)
    x32 = x.float()
    rstd = x32.square().mean(-1).rsqrt()
    a0, a1 = (x32 * rstd.unsqueeze(-1) * affine).chunk(2, -1)
    y = torch.cat((a0 * cos[:, None] - a1 * sin[:, None], a1 * cos[:, None] + a0 * sin[:, None]), -1)
    gradients = torch.autograd.grad(y, (x, affine, sin, cos), dy)
    payload = (y.detach() * 2).to(torch.float8_e4m3fn) if state != "dense" else None
    scales = torch.full((67, 5, 2), 126, dtype=torch.uint8) if payload is not None else None
    reference = autotune._backward_reference(
        dy, None if state == "mxfp8_output" else x.detach(), affine.detach(), sin.detach(), cos.detach(),
        rstd.detach(), payload, scales, 15, x.dtype,
    )
    autotune._check_backward_outputs(gradients, reference)
    dx, _, ds, dc = gradients
    with pytest.raises(AssertionError, match="gradient 1"):
        autotune._check_backward_outputs((dx, torch.zeros_like(affine), ds, dc), reference)
