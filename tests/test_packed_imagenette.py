"""Check packed ViT metadata without an image download or a GPU."""
import numpy as np
import pytest
import torch

from benchmarks.probe_packed_imagenette import copy_pack_
from benchmarks.train_packed_imagenette import B, SHAPES, T, Images, layout, loss_fn


def test_rms_swiglu_initialization():
    import math
    from benchmarks import train_packed_imagenette as vit
    from benchmarks.train_rms_imagenette import initial_stats

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(913)
        model = vit.ViT(vit.rtx.MXFP8MLPConfig())
    assert sum(isinstance(m, torch.nn.RMSNorm) for m in model.modules()) == 2 * vit.DEPTH + 1
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in model.modules())
    assert not model.head.bias.any()
    for block in model.blocks:
        assert block.mlp.activation == "silu" and block.mlp.backward_state == "mxfp8"
        assert block.mlp.hidden_features == 2 * vit.W
        assert torch.equal(block.norm.weight, torch.ones(vit.W))
        assert torch.equal(block.mid.weight, torch.ones(vit.W))
    _, stats = initial_stats(model)
    assert len(stats) == 6 * vit.DEPTH + 2
    for name, obs in stats.items():
        scale = 1 / math.sqrt(2 * vit.DEPTH) if name.endswith(("out_proj.weight", "mlp.down_weight")) else 1.
        # A normal truncated at two standard deviations retains about 88% of sigma.
        assert .016 < obs["std"] / scale < .019
        assert .039 < obs["max_abs"] / scale < .040001


@pytest.mark.parametrize("stream", [torch.float32, torch.bfloat16])
def test_vit_stream_precision(monkeypatch, stream):
    import benchmarks.train_packed_imagenette as vit

    monkeypatch.setattr(vit, "DEPTH", 1)
    monkeypatch.setattr(vit.rtx, "qknorm_rope_scale", lambda q, k, *args, **kw: (q, k))
    model = vit.ViT()
    observed = []

    def record(layer, args, result):
        observed.append((args[0].dtype, result.dtype))

    block = model.blocks[0]
    for layer in (block.norm, block.mid, block):
        layer.register_forward_hook(record)
    cu, sin, cos, pool, _, _ = layout([(2, 2)] * 2)
    batch = torch.randn(8, 192, dtype=torch.bfloat16), cu, sin, cos, pool, torch.arange(2)
    logits = model(batch, lambda q, k, v, **kw: q + k + v, bf16_stream=stream == torch.bfloat16)
    assert observed == [(torch.float32, torch.float32)] * 2 + [(stream, stream)]
    assert logits.dtype == torch.float32
    loss_fn(logits, batch[-1]).backward()
    assert torch.isfinite(model.patch.weight.grad).all()


@pytest.mark.parametrize("shapes", SHAPES.values(), ids=SHAPES.keys())
def test_layout(shapes):
    cu, sin, cos, pool, owner, grid = layout(shapes)
    assert len(shapes) == B and cu[-1] == T and cu.dtype == torch.int32
    assert cu.diff().tolist() == [h * w for h, w in shapes]
    assert torch.all(sin[cu[:-1]] == 0) and torch.all(cos[cu[:-1]] == 1)
    assert grid.min() > 0 and grid.max() < 1
    assert torch.equal(pool.argmax(0), owner)
    torch.testing.assert_close(pool.sum(1), torch.ones(B))


def test_graph_slots_clear_old_targets():
    def pack(shapes):
        cu, sin, cos, pool, _, _ = layout(shapes)
        return torch.randn(len(sin), 3), cu, sin, cos, pool, torch.arange(len(shapes))

    full = pack([(1, 2)] * 4)
    static = tuple(t.clone() for t in full)
    pointers = [t.data_ptr() for t in static]
    small = pack([(2, 2)] * 2)
    copy_pack_(static, small)
    assert static[1].tolist() == [0, 4, 8, 8, 8]
    assert static[-1].tolist() == [0, 1, -100, -100]
    assert not static[4][2:].any()
    logits = torch.randn(4, 10, requires_grad=True)
    loss = loss_fn(logits, static[-1])
    torch.testing.assert_close(loss, loss_fn(logits[:2], small[-1]))
    loss.backward()
    assert not logits.grad[2:].any()
    copy_pack_(static, full)
    assert pointers == [t.data_ptr() for t in static]
    torch.testing.assert_close(static, full)
    for bad in ([(1, 1)] * 8, [(2, 3)]):
        with pytest.raises(ValueError, match="does not fit"):
            copy_pack_(static, pack(bad))


def test_epoch_matches_stream_and_counts_only_real_labels():
    images = Images.__new__(Images)
    images.index = {"train": [(i,) for i in range(2 * B + 3)], "val": [(i,) for i in range(B + 1)]}
    images.bank = list(range(16))
    a, b = list(images.epoch(97)), list(images.epoch(97))
    assert len(a) == len(b) == 2
    for x, y in zip(a, b, strict=True):
        for u, v in zip(x, y, strict=True):
            np.testing.assert_array_equal(u, v)
    val = list(images.epoch(192, training=False))
    assert sorted(i for ids, _, _, count in val for i in ids[:count]) == list(range(B + 1))
