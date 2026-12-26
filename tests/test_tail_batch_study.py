"""Keep validation batches and the exact training sequence order fixed."""

import pytest
import torch

from benchmarks import tail_batch_study as batch


def test_order():
    ids = torch.arange(3016 * 8 * 513, dtype=torch.int32).view(3016, 8, 513)
    rows = batch.Stream(ids)
    assert rows[:1500].shape == (1500, 16, 513)
    assert rows[:1500].view(3000, 8, 513).equal(ids[:3000])
    assert rows[1500:].equal(ids[3000:])
    for i in (0, 1, 1499):
        assert rows[i].equal(ids[i * 2 : i * 2 + 2].reshape(16, 513))
    assert rows[-1].equal(ids[-1])
    assert rows[1500].equal(ids[3000])
    with pytest.raises(IndexError):
        _ = rows[1516]
    with pytest.raises(ValueError):
        batch.Stream(ids[:-1])


def test_matching():
    old = batch.study.CONFIG
    new = batch.CONFIG
    for field in ("steps", "interval"):
        assert (
            getattr(old, field) * old.batch * old.seq
            == getattr(new, field) * new.batch * new.seq
        )
    assert old.depth == new.depth
    with pytest.raises(ValueError), batch.recipe("gate"):
        pass
