"""Private full-expert BF16 solver scheduling and fusion."""

from dataclasses import asdict, replace

import pytest
import torch

from benchmarks.sparse_muon_tune import (
    Schedule,
    _fixture,
    candidates,
    norm_partitions,
    prepare_direction,
    select,
    update,
)
from rtx.kernels.expert_muon import FinishNorm, NormMomentum
from rtx.kernels.expert_muon_apply import BF16Apply

sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)


@pytest.mark.parametrize("down,parts", [(False, 5), (True, 9)])
def test_schedule_space(down, parts):
    options = candidates(down, parts)
    assert options[0] == Schedule(1 if down else 2, 4 if down else 3)
    assert len(options) == len(set(options)) == 17 + int(down)
    assert {(bool(s.publish_unroll), bool(s.norm_parts)) for s in options} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }
    assert not any(s.norm_parts for s in candidates(down, 0))
    assert {s.min_blocks for s in options} == {0, 2, 3}
    for s in options:
        assert Schedule.from_cache(asdict(s)) == s
    with pytest.raises(ValueError):
        Schedule.from_cache(dict(asdict(options[0]), columns=True))
    with pytest.raises(ValueError):
        Schedule.from_cache({"columns": 1, "gram_stages": 4})


@pytest.mark.parametrize(
    "make",
    [
        lambda: BF16Apply(True, 1, publish_unroll=4),
        lambda: BF16Apply(False, min_blocks=1),
        lambda: BF16Apply(False, publish_unroll=1),
        lambda: NormMomentum(3),
        lambda: NormMomentum(5, threads=64),
        lambda: FinishNorm(8),
    ],
)
def test_invalid_fusions(make):
    with pytest.raises(ValueError):
        make()


@sm120
@pytest.mark.parametrize("down", [False, True])
@torch.no_grad()
@pytest.mark.parametrize("prefetch", [False, True])
def test_bank_replay(down, prefetch):
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.stream(torch.cuda.Stream()):
        args, reset, outputs = _fixture(device, down)
        _, _, m, grad, clip, _, rates = args
        parts = norm_partitions(device, down)
        base = candidates(down, parts)[0]
        fused = replace(
            base,
            publish_unroll=8 if prefetch else (4 if down else 2),
            norm_parts=parts,
            vector_div=1,
            overlap_apply=1,
            overlap_poly=1,
            poly_stages=3,
        )
        reset()
        update(fused, down, *args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            update(fused, down, *args)
        for scale in (1.0, 1e-9, 100.0):
            reset()
            grad.normal_(std=0.007 * scale)
            grad[0].zero_()
            grad[1].copy_(grad[1, :1].clone())
            m[1].zero_()
            m.mul_(scale)
            clip.fill_(0.37 if scale < 1 else 1.0)
            rates[1].fill_(-0.0001 if scale < 1 else -0.002)
            before = m.clone()
            if parts:
                ref = torch.empty_like(grad)
                got = torch.empty_like(grad)
                prepare_direction(base, m.clone(), grad, clip, ref)
                prepare_direction(fused, m.clone(), grad, clip, got)
                assert torch.equal(ref, got)
            update(base, down, *args)
            expected = [x.clone() for x in outputs]
            reset()
            m.copy_(before)
            outputs[1].fill_(float("nan"))
            outputs[3].fill_(float("nan"))
            graph.replay()
            for x, y in zip(outputs, expected, strict=True):
                assert torch.equal(x, y)


@sm120
@torch.no_grad()
def test_bank_selection_cache(tmp_path, monkeypatch):
    from benchmarks import sparse_muon_tune as tune

    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.stream(torch.cuda.Stream()):
        state = torch.cuda.get_rng_state()
        winner, info = select(device, True, root=tmp_path)
        assert not info["cached"] and not info["rejected"]
        assert torch.equal(state, torch.cuda.get_rng_state())
        monkeypatch.setattr(tune, "_fixture", lambda *_: pytest.fail("retuned on hit"))
        hit, info = select(device, True, root=tmp_path)
        assert info["cached"] and hit == winner
