"""Regenerate bidirectional E128 inference results and reject drift."""

import json

import numpy as np
import pytest

from benchmarks.e32_masked import IGNORE, corrupt
from benchmarks.report_masked_e128 import ROOT
from benchmarks.report_masked_inference import report, verify_e128

ARCHIVE = ROOT / "inference"
TOKENS = (128, 512, 4096, 8192, 32768)


def test_rebuild(tmp_path):
    for p in ARCHIVE.glob("maskedqual*.json"):
        (tmp_path / p.name).symlink_to(p.resolve())
    report(tmp_path, e128=True)
    assert (tmp_path / "paired.csv").read_bytes() == (
        ARCHIVE / "paired.csv"
    ).read_bytes()
    # Masks depend only on positions and the seed. No training corpus needed.
    held = corrupt(np.zeros((16, 64, 512), dtype=np.uint16), 19873)
    assert (held[:, 1, :, :128] != IGNORE).sum() == 19667
    assert (held[:, 1] != IGNORE).sum() == 78848


@pytest.mark.parametrize(
    "field", ("quota", "readout", "plan", "shape", "eager", "weights")
)
def test_reject_mismatch(field):
    train = json.loads((ROOT / "adamw741.json").read_bytes())
    trial = json.loads((ARCHIVE / "maskedqual0.timed.json").read_bytes())
    if field == "quota":
        trial["meta"]["router"]["config"]["quota_threshold"] = 1024
    elif field == "readout":
        trial["meta"]["endpoints"][-1][2] = None
    elif field == "plan":
        del trial["modes"]["nv"]["plans"][1]["reuse"]["128"]
    elif field == "shape":
        del trial["modes"]["mx"]["calls"]["32768"]
    elif field == "eager":
        trial["captures"]["512"]["scores"]["nv"]["eager_relative_l2"] = float("nan")
    else:
        trial["meta"]["weights"] = ""
    with pytest.raises(AssertionError):
        verify_e128(train, trial, TOKENS)
