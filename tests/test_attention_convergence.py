"""The matched training report must reject different data even with identical losses."""
import json

import pytest

from benchmarks.report_attention_convergence import compare, paired_delta
from benchmarks.train_attention_convergence import HOLDOUT, step_policy


def _score():
    return dict(bits=1., accuracy=.5, targets=2 * HOLDOUT, batches=[[1., 2, 1]] * HOLDOUT)


def _run(root, arm, digest):
    folder = root / arm
    folder.mkdir()
    cfg = dict(steps=1, interval=1, lr=.0003, arm=arm, ordinal="0", parameters=100, initial="weights")
    (folder / "config.json").write_text(json.dumps(cfg))
    row = dict(validation=_score(), elapsed_s=1)
    final = dict(row, step=1, stream=digest, train_nll=1., grad_norm=.4, peak_bytes=10,
                 lr=step_policy(1, 1, cfg["lr"])[0])
    (folder / "metrics.jsonl").write_text(json.dumps(dict(row, step=0)) + "\n" + json.dumps(final))
    scores = dict(step=1, stream=digest, arm=arm, holdout="held", common=_score(), native=_score())
    (folder / "holdout.json").write_text(json.dumps(scores))


def test_paired_training_checks_stream(tmp_path):
    _run(tmp_path, "reference", "same")
    _run(tmp_path, "both", "different")
    with pytest.raises(ValueError, match="mismatched"):
        compare(tmp_path, "both")


def test_paired_training_equal(tmp_path):
    for arm in ("reference", "both"):
        _run(tmp_path, arm, "same")
    results, delta = compare(tmp_path, "both")
    assert len(results) == 2
    assert delta["common"]["bits_interval"] == [0., 0.]
    assert delta["native"]["accuracy_interval"] == [0., 0.]


def test_unequal_holdout():
    other = _score()
    other["batches"][0] = [1., 3, 1]
    with pytest.raises(ValueError, match="unmatched"):
        paired_delta(_score(), other)
