"""Mask isolation, attention policy and shared-precision checks for the E32 study."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks import e32_masked as task


def test_hidden_values_do_not_enter_model():
    raw = np.random.default_rng(182).integers(0, 257, (3, 4, 512), dtype=np.uint16)
    x, y = task.corrupt(raw, 11).transpose(1, 0, 2, 3)
    hidden = x == task.MASK
    assert (hidden.sum(-1) == 77).all()
    assert np.array_equal(y != task.IGNORE, hidden)
    assert np.array_equal(np.where(hidden, y, x), raw)
    assert (raw == 256).any()
    other = raw.copy()
    other[hidden] = (other[hidden] + 1) % 257
    assert np.array_equal(task.corrupt(other, 11)[:, 0], x)
    assert not np.array_equal(task.corrupt(raw, 12)[:, 0], x)
    raw[0, 0, 0] = task.MASK
    with pytest.raises(ValueError):
        task.corrupt(raw, 11)


def test_score_only_hidden_and_exclude_mask_class():
    raw = np.arange(1024, dtype=np.uint16).reshape(1, 2, 512) % 257
    batch = torch.from_numpy(task.corrupt(raw, 128)[0])
    logits = torch.randn(2, 512, 258, requires_grad=True)
    batch[1, 0, torch.nonzero(batch[1, 0] >= 0)[0]] = 256

    def model(x):
        assert torch.equal(x == task.MASK, batch[1] >= 0)
        return logits

    loss, acc = task.score(model, batch)
    target = batch[1]
    chosen = target >= 0
    ref = logits[chosen][:, :257]
    torch.testing.assert_close(
        loss, torch.nn.functional.cross_entropy(ref, target[chosen])
    )
    torch.testing.assert_close(acc, (ref.argmax(1) == target[chosen]).float().mean())
    loss.backward()
    assert torch.count_nonzero(logits.grad[~chosen]) == 0
    assert torch.count_nonzero(logits.grad[:, :, 257]) == 0


def test_unmasked_suffix_visible_only_in_bidi_attention(monkeypatch):
    from benchmarks import tail_fast_rope as rope
    from benchmarks.situ_h128_front import _attention

    monkeypatch.setattr(rope.Pair, "apply", lambda x, *unused: (x * 0, x * 0, x))
    attn = SimpleNamespace(
        qk_norm=SimpleNamespace(
            q_weight=torch.ones(1), k_weight=torch.ones(1), eps=1e-6
        ),
        rope=SimpleNamespace(values=lambda n: (torch.ones(n), torch.zeros(n))),
        qkv_proj=lambda x: x.unsqueeze(2),
        out_proj=lambda x: x,
    )
    x = torch.tensor([[[0.0], [2.0]]])
    assert _attention(attn, x)[0, 0, 0] == 0
    attn.causal = False
    assert _attention(attn, x)[0, 0, 0] == 1


@pytest.mark.parametrize("fail", (False, True))
def test_common_readout_restores_weights(fail):
    mx = SimpleNamespace(model=torch.nn.Linear(1, 1), key="mx")
    nv = SimpleNamespace(model=torch.nn.Linear(1, 1), key="publish")
    orig = mx.model.weight.detach().clone()

    def check(_):
        if torch.equal(mx.model.weight, nv.model.weight):
            if fail:
                raise RuntimeError("scoring failed")
            return [3.0, 0.25]
        return [2.0, 0.5]

    mx.check = check
    if fail:
        with pytest.raises(RuntimeError, match="scoring failed"):
            task.common_readout(mx, nv, None, {"mx": [2.0, 0.5]})
    else:
        assert task.common_readout(mx, nv, None, {"mx": [2.0, 0.5]})["publish"] == [
            3.0,
            0.25,
        ]
    assert torch.equal(mx.model.weight, orig)


def test_e32_masked_archives(tmp_path):
    from pathlib import Path

    from benchmarks.report_e32_masked import report

    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal"
    archive = root / "masked_e32"
    for source in archive.glob("mlm*.json"):
        (tmp_path / source.name).symlink_to(source)
    report(
        tmp_path,
        [
            archive / "maskstack0.json",
            root / "quant_prep/e32_decoder/stack/stack1.json",
        ],
    )
    for name in ("updates.csv", "scores.csv", "summary.csv"):
        assert (tmp_path / name).read_bytes() == (archive / name).read_bytes()


def test_shared_adjoint_changes_only_backward():
    from dataclasses import replace

    from benchmarks.tune_shared_situ_adjoint import candidates
    from rtx.experimental_situ_moe import SHARED_SCHEDULE

    p = {
        "adjoint_path": "paired_wide",
        "pack_scales": True,
        "joint_dy": True,
        "joint_tile": "64x32x128",
        "down_dw_tile": "64x128",
    }
    plans = [replace(SHARED_SCHEDULE, **entry) for entry in candidates(p)]
    assert len(plans) == len(set(plans)) == 16
    assert plans[0] == replace(SHARED_SCHEDULE, **p)
    assert {
        replace(plan, gu_dw_tile="", down_dw_tile="", dw_k128=False, joint_tile="")
        for plan in plans
    } == {replace(plans[0], down_dw_tile="", joint_tile="")}
