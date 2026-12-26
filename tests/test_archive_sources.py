"""Archived code drift must never authorize changing the measured inputs."""

import hashlib
import json

from benchmarks.archive_sources import same_revision, same_sources


def test_exact_manifest_pin():
    captured = {"nested": {"code.py": "a" * 64}, "protocol.md": "c" * 64}
    current = {**captured, "nested": {"code.py": "b" * 64}}
    pin = hashlib.sha256(json.dumps(captured, sort_keys=True).encode()).hexdigest()
    assert same_sources(current, current)
    assert not same_sources(captured, current)
    assert same_sources(captured, current, pin)
    assert not same_sources({**captured, "nested": {"code.py": "d" * 64}}, current, pin)
    assert not same_sources(captured, {**current, "protocol.md": "e" * 64}, pin)
    assert not same_sources(captured, {**current, "extra.py": "f" * 64}, pin)


def test_revision_is_bound_to_filename():
    old = "364b7d492883201b37e96ca3fe6e35c5ec58e8a934a6689443784dc15d9b4820"
    assert same_revision("pingpong.py", old, "a" * 64)
    assert not same_revision("eden_projection.py", old, "a" * 64)
    assert not same_revision("pingpong.py", "0" * 64, "a" * 64)
