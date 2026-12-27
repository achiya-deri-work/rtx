"""Whole-sequence rebatching and matched 1B measurement accounting."""

import json

import pytest
import torch

from benchmarks import report_packed_batch as report
from benchmarks import train_packed_batch as train


@pytest.mark.parametrize("load", report.LOADS)
def test_whole_batch_offsets(load):
    steps = 12
    width = train.base.T
    ids = (torch.arange(steps * width) % 257).short().view(steps, width)
    idx = torch.tensor([0, 511, 512, width - 1], dtype=torch.int16).repeat(steps, 1)
    targets = ids.gather(1, idx.long())
    x, col, y = train.rebatch((ids, idx, targets), load, steps)
    assert x.shape == (steps * 512 // load, load * 25)
    assert col.dtype == torch.int32
    assert col[0, -1] == x.size(1) - 1
    assert torch.equal(x.flatten(), ids.flatten())
    assert torch.equal(y.flatten(), targets.flatten())
    assert torch.equal(x.gather(1, col.long()), y)


def test_interval_accounting(tmp_path):
    folder = tmp_path / "512"
    folder.mkdir()
    manifest = {
        "load": 512,
        "batch_tokens": 12800,
        "steps": 2,
        "tokens": 25600,
        "split_sequences": 0,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    events = [
        {"event": "verified", "time": 5},
        {
            "event": "validation",
            "time": 9,
            "step": 0,
            "tokens": 0,
            "val_loss": 5,
            "val_accuracy": 0,
        },
        {
            "event": "validation",
            "time": 11,
            "step": 2,
            "tokens": 25600,
            "val_loss": 1,
            "val_accuracy": 0.8,
        },
    ]
    (folder / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (folder / "steps.csv").write_text(
        "step,tokens,loss,accuracy,norm,clip,seconds,repairs\n"
        "1,12800,4,0.3,2,.5,.7,0\n2,25600,2,0.7,.4,1,.1,0\n"
    )
    _, result = report.read(tmp_path, 512)
    assert result["complete"] and result["setup"] == 4
    assert result["wall"] == 12.8
    assert result["timing"] == [100, 100, 100]
    point = result["run"][-1]
    assert point["train_loss"] == 3 and point["train_accuracy"] == 50
    assert point["clipped"] == 50 and point["accuracy"] == 80
