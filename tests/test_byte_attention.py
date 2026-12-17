"""Boundary, target and changing-offset checks for the paired byte LM study."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from benchmarks.train_byte_attention import (
    IGNORE, MASK, SEP, SLOTS, TASKS, ByteLM, capture, examples, split_windows, step_policy,
)


def test_causal_boundaries_and_positions():
    ids, labels, pos, cu = examples([4, 5, SEP, 9, 8, 7, 6, SEP, 3], 3, mlm=False, seed=7)
    assert ids.tolist() == [4, 5, SEP, 9, 8, 7, 6, SEP, 3]
    assert labels.tolist() == [5, SEP, IGNORE, 8, 7, IGNORE, SEP, IGNORE, IGNORE]
    assert pos.tolist() == [0, 1, 2, 0, 1, 2, 0, 1, 0]
    assert cu.dtype == torch.int32 and cu.shape == (SLOTS + 1,)
    assert cu[:5].tolist() == [0, 3, 6, 8, 9]
    assert torch.all(cu[5:] == len(ids))


def test_masked_bytes_are_reproducible_and_separators_are_never_targets():
    text = np.tile(np.arange(257), 20)
    ids, labels, pos, cu = examples(text, 512, mlm=True, seed=2, rate=.3)
    selected = labels != IGNORE
    source = torch.tensor(text)
    assert torch.equal(labels[selected], source[selected])
    assert torch.equal(ids[~selected], source[~selected])
    assert not selected[source == SEP].any()
    assert .27 < selected.float().mean() < .33
    assert .75 < (ids[selected] == MASK).float().mean() < .85
    hidden, expected, _, _ = examples(text, 512, mlm=True, seed=2, rate=.3, evaluation=True)
    assert torch.equal(labels, expected)
    assert torch.equal(hidden == MASK, selected)
    assert torch.equal(hidden[~selected], source[~selected])


def test_disjoint_train_and_heldout_windows():
    source = np.tile([2, 3, 4, 5, SEP], 100)
    train, heldout = split_windows(source, 16, 25, 2, 841)
    assert len(set(train)) == 25
    assert np.diff(np.sort(train)).min() >= 16
    assert SEP in source[max(train) + 16 - 1:heldout.start]
    assert heldout.stop == len(source)
    np.testing.assert_array_equal(train, split_windows(source, 16, 25, 2, 841)[0])
    with pytest.raises(ValueError, match="disjoint"):
        split_windows(source, 16, 30, 2, 841)
    with pytest.raises(ValueError, match="segments"):
        examples([1, SEP] * 65, 128, mlm=False, seed=1)


def test_matched_initialization_and_decay():
    for mx in (False, True):
        torch.manual_seed(42)
        model = ByteLM("bidi", mx, 1, 1024)
        if not mx:
            reference = model.state_dict()
        else:
            torch.testing.assert_close(model.state_dict(), reference, atol=0, rtol=0)
    assert step_policy(128, 2048, 1) == (1., .30)
    assert step_policy(2048, 2048, 1) == pytest.approx((.1, .15))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
@pytest.mark.parametrize("mx", [False, True])
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_replay_uses_new_bytes_offsets_and_gradients(task, mx, head_dim):
    def batch(data):
        return tuple(t.cuda() for t in examples(data, 128, mlm=task == "bidi", seed=42))

    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(1)
        model = ByteLM(task, mx, 1, 128, head_dim).cuda()
        buffers = batch([*range(127), SEP] * 4)
        graph, loss = capture(model, buffers)
        changed = batch([*range(63), SEP] * 8)
        for slot, src in zip(buffers, changed, strict=True):
            slot.copy_(src)
        graph.replay()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        ids, targets, pos, cu = changed
        eager = F.cross_entropy(model(ids, pos, cu), targets)
        eager.backward()
        torch.testing.assert_close(loss, eager.detach(), rtol=1e-5, atol=1e-5)
        for grad, p in zip(grads, model.parameters(), strict=True):
            assert torch.isfinite(grad).all()
            assert (grad - p.grad).norm() <= .001 * p.grad.norm() + 1e-7


def test_extra_holdout_excludes_all_training_and_adjacent_stories():
    from benchmarks.evaluate_byte_attention import holdout_offsets

    data = np.tile([1, 2, 3, SEP], 4096)
    configs = [dict(tokens=32, bound=32, steps=60, seed=s, val_batches=4, validation_start=len(data) - 128)
               for s in (841, 842)]
    offsets = holdout_offsets(data, configs, 16, 41)
    assert offsets == holdout_offsets(data, configs, 16, 41)
    assert np.diff(sorted(offsets)).min() >= 64
    for cfg in configs:
        train, val = split_windows(data, 32, 60, 4, cfg["seed"])
        assert max(offsets) + 64 <= val.start
        assert all(abs(train - start).min() >= 64 for start in offsets)
    with pytest.raises(ValueError, match="not enough"):
        holdout_offsets(data, configs, 512, 41)


def test_holdout_comparison_uses_matched_denominators():
    from benchmarks.evaluate_byte_attention import difference

    a = dict(bits=1., batches=[[2., 2, 1], [4., 4, 2]])
    b = dict(bits=1.2, batches=[[2., 2, 1], [5., 4, 2]])
    report = difference(a, b, 42)
    assert report["delta_bits"] == pytest.approx(.2)
    assert report["window_interval"][0] == 0
    b["batches"][0][1] = 3
    with pytest.raises(ValueError, match="denominators"):
        difference(a, b, 42)


def test_stream_unique_utf8_documents(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from benchmarks.prepare_byte_attention import prepare

    source, output = tmp_path / "text.parquet", tmp_path / "ids.npy"
    doc = "á" * 192
    pq.write_table(pa.table({"text": ["short", doc, doc, "b" * 500]}), source)
    assert prepare(source, output, 390)["documents"] == 2
    ids = np.load(output)
    assert ids.dtype == np.uint16
    assert ids.tolist() == [*doc.encode(), SEP, *b"bbbbb"]
    with pytest.raises(ValueError, match="new"):
        prepare(source, output, 390)


@pytest.mark.parametrize("task", TASKS)
def test_wide_heads(task):
    dense = ByteLM(task, False, 1, 1024, head_dim=128)
    mx = ByteLM(task, True, 1, 1024, head_dim=128)
    mx.load_state_dict(dense.state_dict(), strict=True)
    assert mx.embed.embedding_dim == 1024
    assert mx.cos.shape == mx.sin.shape == (1024, 64)
    assert mx.blocks[0].up.out_features == 3072
    assert mx.blocks[0].qkv.out_features == (1536 if task == "causal_gqa" else 3072)
