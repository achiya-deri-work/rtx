"""Shared MXFP8 expert preparation, selection and graph replay."""

from dataclasses import replace

import pytest
import torch

from rtx.autotune import mlp
from rtx.mlp import MXFP8MLPConfig, mxfp8_mlp
from tests.test_pingpong import DEVICE


def adapter_for(m, k, h, state="mxfp8"):
    x, gu, down = [
        torch.empty(*shape, dtype=torch.bfloat16, device="meta")
        for shape in ((m, k), (2 * h, k), (k, h))
    ]
    return mlp.make_mlp_adapter(
        x, gu, down, backward_state=state, _reference_cache={"values": (x, None)}
    )


def fake_device(monkeypatch):
    monkeypatch.setattr(mlp, "_validate", lambda *a: None)
    monkeypatch.setattr(mlp, "_mlp_hardware", lambda _: DEVICE)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())


def test_paired_seed_and_cache(monkeypatch):
    fake_device(monkeypatch)
    adapter = adapter_for(7680, 768, 256)
    seeds = mlp.mlp_structural_seeds(adapter, "mxfp8", "train")
    cfg = next(c for c in seeds[:4] if c.saved_vector_pack == "both")
    assert cfg.saved_gate_quant and cfg.saved_reblock
    assert adapter.rejection(cfg) is None
    assert adapter.deserialize(adapter.serialize(cfg)) == cfg
    assert MXFP8MLPConfig.from_json(cfg.to_json()) == cfg
    modes = [replace(cfg, saved_vector_pack=v) for v in ("none", "gate", "both")]
    assert len({adapter.config_id(c) for c in modes}) == 3
    assert "saved_vector_pack" not in modes[0].to_dict()
    assert "saved_vector_pack" not in adapter.serialize(modes[0])
    assert adapter.rejection(replace(cfg, saved_reblock_warps=4))
    assert adapter.rejection(replace(cfg, saved_gate_quant=False))
    assert mlp._mlp_bf16_dw_challenger(cfg).saved_vector_pack == "none"
    with pytest.raises(ValueError, match="saved_vector_pack"):
        replace(cfg, saved_vector_pack="unknown")


@pytest.mark.parametrize(
    "m,state", [(7712, "mxfp8"), (7680, "bf16"), (7680, "recompute")]
)
def test_no_implicit_packing(monkeypatch, m, state):
    fake_device(monkeypatch)
    adapter = adapter_for(m, 768, 256, state)
    assert "saved_vector_pack" not in adapter.axes
    assert all(
        c.saved_vector_pack == "none"
        for c in mlp.mlp_structural_seeds(adapter, "mxfp8", "train")
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "m,k,h", [(4096, 512, 128), (7680, 768, 256), (8192, 768, 384)]
)
def test_replay_two_live_forwards(m, k, h, monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from rtx import _saved_mlp

    with monkeypatch.context() as patch:
        fake_device(patch)
        adapter = adapter_for(m, k, h)
        seeds = mlp.mlp_structural_seeds(adapter, "mxfp8", "train")
    cfg = next(c for c in seeds if c.saved_vector_pack == "both")
    control = replace(cfg, saved_vector_pack="none")
    tensors = [
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
        for shape in ((m, k), (m, k), (2 * h, k), (k, h))
    ]
    x, other, gu, down = tensors
    dy = torch.randn_like(x)
    calls = []
    original = _saved_mlp._pack_down

    def observe(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(_saved_mlp, "_pack_down", observe)

    def step(config):
        ys = tuple(
            mxfp8_mlp(t, gu, down, config=config, backward_state="mxfp8")
            for t in (x, other)
        )
        return *ys, *torch.autograd.grad(ys, tensors, (dy, dy))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(cfg)
        assert len(calls) == 2
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step(cfg)
        for i in range(2):
            with torch.no_grad():
                for t in (*tensors, dy):
                    t.normal_()
                if i:
                    dy[:128].zero_()
                    x[-32:] = 448
            expected = step(control)
            graph.replay()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
