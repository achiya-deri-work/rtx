"""The archived study must reproduce from matched, complete records."""

import gzip
import json
from pathlib import Path

import pytest

from benchmarks.report_cute_byte import compare

ROOT = Path(__file__).resolve().parents[1] / "docs/byte_attention/cute20"


def records(task):
    return json.loads(gzip.decompress((ROOT / f"{task}.json.gz").read_bytes()))


@pytest.mark.parametrize("task", ["bidi", "causal", "causal_gqa"])
def test_reproduce_metrics(task):
    rows = records(task)
    assert len(rows) == 8
    result = compare(rows)
    archived = json.loads((ROOT / "comparison.json").read_text())[task]
    for policy, expected in archived.items():
        assert [s["seed"] for s in result[policy]["seeds"]] == [923, 927]
        for k in ("native", "common", "native_delta", "common_delta", "speedup", "tokens_s"):
            assert result[policy][k] == pytest.approx(expected[k], abs=1e-10, rel=1e-12)


def test_unmatched_runs_rejected():
    rows = records("causal")
    with pytest.raises(ValueError, match="incomplete arm"):
        compare(rows[:-1])
    rows[0]["initial"] = "other"
    with pytest.raises(ValueError, match="different initialization"):
        compare(rows)
