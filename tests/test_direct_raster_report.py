"""Reject changed controls or missing trials in the direct projection study."""

import json

import pytest

from benchmarks.report_direct_raster import ROOT, summarize


def test_audit_direct():
    doc = json.loads((ROOT / "gpu0-32768-1536.json").read_text())
    row = summarize(doc, 0, 32768, 1536)
    assert row["pass"] and row["fwd"] == "k256_full_n"
    doc["groups"][1].reverse()
    with pytest.raises(ValueError, match="interleaving"):
        summarize(doc, 0, 32768, 1536)


def test_audit_errors():
    doc = json.loads((ROOT / "gpu0-32768-512.json").read_text())
    row = summarize(doc, 0, 32768, 512)
    assert not row["pass"] and row["joint"] > 2
    doc["trials"]["mx"].pop()
    with pytest.raises(ValueError, match="eight"):
        summarize(doc, 0, 32768, 512)
