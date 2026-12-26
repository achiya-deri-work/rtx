"""Verify the optimized E128 paths honor masked-byte attention and routing."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("nv", (False, True))
def test_optimized_attention_sees_future_only_in_bidirectional_mode(monkeypatch, nv):
    from benchmarks.situ_h128_front import _packed_attention, _panel_attention
    from benchmarks.situ_h128_rotary import DirectPair
    from benchmarks.situ_rotary_panels import MXPair

    x = torch.tensor([[[0.0], [2.0]]], requires_grad=True)
    qk = torch.zeros_like(x).unsqueeze(-1)
    norm = torch.ones(1)

    def project(x, w, weights, *rest):
        assert torch.equal(weights, torch.stack((norm, norm)))
        return qk, qk, x.reshape_as(qk)

    monkeypatch.setattr(DirectPair if nv else MXPair, "apply", project)
    att = SimpleNamespace(
        qk_norm=SimpleNamespace(q_weight=norm, k_weight=norm),
        qkv_proj=SimpleNamespace(weight=None, plan=(), b=None),
        rope=SimpleNamespace(values=lambda n: (None, None)),
        rotary_panel=(),
        out_proj=lambda x: x,
    )
    forward = _packed_attention if nv else _panel_attention
    assert forward(att, x)[0, 0, 0] == 0
    att.causal = False
    first = forward(att, x)[0, 0, 0]
    assert first == 1
    first.backward()
    assert x.grad.tolist() == [[[0.5], [0.5]]]


def test_packed_experts_use_sample_transport(monkeypatch):
    from benchmarks.compare_situ_packed_decoder import PackedBank
    from rtx import _routing_sequence

    class ReachedPool(Exception):
        pass

    router = object()

    def pooled(actual, x, length):
        assert actual is router and length == 512
        assert x.shape == (32768, 2)
        raise ReachedPool

    monkeypatch.setattr(_routing_sequence, "pooled_route", pooled)
    bank = PackedBank.__new__(PackedBank)
    torch.nn.Module.__init__(bank)
    bank.router = router
    bank.sinkhorn_length = 512
    with pytest.raises(ReachedPool):
        bank(torch.zeros(64, 512, 2))


def test_restore_common_masters(monkeypatch):
    from benchmarks import train_masked_e128 as study

    left = torch.nn.Linear(1, 1, bias=False)
    before = left.weight.detach().clone()
    target = SimpleNamespace(model=left, fn=None)

    def copy(nv, model):
        with torch.no_grad():
            model.weight.add_(1)

    def fail(*args):
        raise RuntimeError("readout interrupted")

    monkeypatch.setattr(study.packed.previous, "copy_model", copy)
    monkeypatch.setattr(study.audit, "measure", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        study.common(None, target, None, None)
    assert torch.equal(before, left.weight)


def test_clock_rounds_to_next_checkpoint():
    from benchmarks.report_masked_e128 import ORDERS, measure

    rows = []
    step = dict.fromkeys("AB", 12)
    for group, order in enumerate(ORDERS):
        for k in order:
            step[k] += 93
            ms = 4 if k == "A" else 3
            r = {
                "group": group,
                "arm": k,
                "step": step[k],
                "wall_ms": ms,
                "gpu_ms": ms,
                "phase_ms": [1, 1, 1],
                "native": [step[k] / 2000, 0.3],
                "peak_extra": 0,
            }
            if k == "B" and (step[k] - 12) % 372 == 0:
                r["common"] = [0.3, 0.8]
            rows.append(r)
    d = {
        "rows": rows,
        "opt": "muon",
        "seed": 741,
        "repeats": 93,
        "setup": {key: {"peak_extra": 0, "resident": 1} for key in "AB"},
        "history": {key: [[1, 0.3, 0.25]] for key in "AB"},
        "ratios": dict.fromkeys(("wall_ms", "gpu_ms"), [4 / 3] * 4),
    }
    _, _, curves = measure(d)
    assert curves[0]["mx_time_step"] == 105
    assert curves[1]["mx_time_step"] == 198
    assert curves[-1]["mx_time_step"] == 1128
    assert curves[-1]["time_loss_delta"] == pytest.approx((1500 - 1128) / 2000)
