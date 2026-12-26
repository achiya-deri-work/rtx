"""Inference snapshot lifecycle and first-hit packed linear execution."""

import pytest
import torch
from torch import nn

import rtx

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_context_restore():
    grad = torch.is_grad_enabled()
    with rtx.inference() as session:
        assert torch.is_inference_mode_enabled()
        assert session.policy == rtx.AutotunePolicy.preset("extensive")
        with pytest.raises(ValueError, match="No RTX"):
            session.prepare(nn.Linear(2, 4))
        with pytest.raises(ValueError, match="config"):
            session.prepare(nn.Linear(2, 4), filter_fn=lambda *_: True)
    assert torch.is_grad_enabled() == grad


@gpu
@pytest.mark.parametrize("fmt", ["MXFP8", "NVFP4"])
def test_inference_snapshot(tmp_path, fmt):
    cls = getattr(rtx, fmt + "Linear")
    layer = cls(
        256, 256, bias=False, device="cuda", dtype=torch.bfloat16, autotune=False
    )
    src = nn.Sequential(layer, nn.ReLU(), layer)
    before = layer.weight.detach().clone()
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=3, max_seconds=20)
    with rtx.inference(src, policy=policy, cache_dir=tmp_path) as model:
        assert src.training and layer.training and not model.training
        assert model[0] is model[2]
        assert model[0].weight_mode == "prequantized"
        assert model[0].tuning_policy == policy
        y = model(x)
        changed = model(-x)
        assert not y.equal(changed)
        ptr = model[0].weight_data.data_ptr()
        assert torch.isfinite(y).all() and model(x).equal(y)
        compiled = torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        assert torch.equal(compiled(x), y)
        assert ptr == model[0].weight_data.data_ptr()
        with rtx.inference(model[0], policy=policy, cache_dir=tmp_path) as clone:
            assert clone.weight_data.data_ptr() != ptr
            assert clone(x).equal(model[0](x))
    assert torch.equal(before, layer.weight)
    with torch.no_grad():
        layer.weight.zero_()
        assert torch.equal(model(x), y)
    assert any(p.is_file() for p in tmp_path.rglob("*"))


@gpu
def test_explicit_ptq(tmp_path):
    layer = nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    source = nn.ModuleList([layer, layer])
    with rtx.inference(cache_dir=tmp_path) as session:
        config = rtx.MXFP8WeightOnlyConfig()
        with pytest.raises(ValueError, match="aliases"):
            session.prepare(source, config=config, filter_fn=lambda m, n: n == "0")
        packed = session.prepare(source, config=config)
        assert source[0] is layer and packed[0] is packed[1]
        assert packed[0].weight_mode == "prequantized"


@gpu
def test_attention_snapshot():
    layer = rtx.MXFP8Attention(512, num_heads=8, head_dim=64, rope=False, device="cuda")
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 128, 256], device="cuda", dtype=torch.int32)
    with rtx.inference(layer) as frozen:
        assert layer.training
        y = frozen(x, cu_seqlens=cu, max_seqlen=128)
        ref = layer.eval().prepare_inference()(x, cu_seqlens=cu, max_seqlen=128)
        assert torch.equal(y, ref)
        for p in layer.parameters():
            p.zero_()
        assert torch.equal(y, frozen(x, cu_seqlens=cu, max_seqlen=128))
    with rtx.inference() as session:
        mixed = nn.ModuleList(
            [
                layer,
                nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.bfloat16),
            ]
        )
        fast = session.prepare(mixed, config=rtx.MXFP8WeightOnlyConfig())
        assert isinstance(fast[0].q_proj, nn.Linear)
        assert fast[1].weight_mode == "prequantized"


@gpu
@pytest.mark.parametrize("fmt", ["MXFP8", "NVFP4"])
def test_snapshot_reload_and_guards(tmp_path, fmt):
    cls = getattr(rtx, fmt + "Linear")
    layer = cls(
        256, 256, bias=False, device="cuda", dtype=torch.bfloat16, autotune=False
    )
    x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=2, max_seconds=20)
    with rtx.inference(policy=policy, cache_dir=tmp_path) as setup:
        first = setup.prepare(layer)
        y = first(x)
        checkpoint = tmp_path / "packed.pt"
        torch.save(first.state_dict(), checkpoint)
        layer.weight.zero_()
        second = setup.prepare(layer)
        assert not torch.equal(y, second(x))
        assert torch.equal(y, first(x))
        second.load_state_dict(torch.load(checkpoint, weights_only=True))
        assert torch.equal(y, second(x))
        with pytest.raises(RuntimeError, match="inference-only"):
            second.train()
        with pytest.raises(TypeError):
            second.to(dtype=torch.float32)
        assert torch.equal(y, second(x))
    assert layer.training and layer.weight.dtype == torch.bfloat16


def test_no_implicit_ordinary_format():
    with (
        pytest.raises(ValueError, match="with a model"),
        rtx.inference(config=rtx.MXFP8WeightOnlyConfig()),
    ):
        pass
    with (
        pytest.raises(ValueError, match="weight-only config"),
        rtx.inference(nn.Linear(2, 2), filter_fn=lambda *_: True),
    ):
        pass


@gpu
@pytest.mark.parametrize("fmt", ["MXFP8", "NVFP4"])
def test_mixed_snapshot_batches_source_release(tmp_path, fmt, monkeypatch):
    import rtx._inference as setup
    from rtx import ptq

    def linear():
        return nn.Linear(256, 256, bias=False, device="cuda", dtype=torch.bfloat16)

    shared = linear()
    dynamic = rtx.MXFP8Linear(256, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    src = nn.ModuleList([shared, dynamic, shared, linear(), linear()])
    config = getattr(rtx, fmt + "WeightOnlyConfig")()
    released = []
    release = ptq._release_async_packing_sources

    def track(tensors):
        released.append(len(tensors))
        release(tensors)

    monkeypatch.setattr(ptq, "_release_async_packing_sources", track)
    monkeypatch.setattr(setup, "_release_async_packing_sources", track)
    with rtx.inference(
        src,
        config=config,
        filter_fn=lambda m, n: isinstance(m, nn.Linear) and n != "4",
        cache_dir=tmp_path,
    ) as model:
        assert len(released) == 1 and released[0] >= 6
        assert model[0] is model[2]
        assert isinstance(model[0], getattr(rtx, fmt + "Linear"))
        assert isinstance(model[1], rtx.MXFP8Linear)
        assert model[3].weight_mode == model[1].weight_mode == "prequantized"
        assert type(model[4]) is nn.Linear
        assert src[0] is shared and src.training
        for buf in model.buffers():
            while buf is not None:
                assert not hasattr(buf, "_base_inputs")
                buf = buf._base
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with (
        pytest.raises(RuntimeError, match="outside CUDA graph capture"),
        rtx.inference(src, config=config),
    ):
        pass
    assert len(released) == 1
