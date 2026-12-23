import json
import sqlite3
from dataclasses import asdict, replace

import pytest

from benchmarks import index_interactions as data
from benchmarks import interaction_cohort as cohort


def test_coverage():
    specs = cohort.models()
    assert len({replace(m, depth=1) for m in specs}) == 100
    assert sum(m.causal for m in specs) == sum(m.experts > 0 for m in specs) == 50
    assert sum(m.kv != m.heads for m in specs) == 50
    assert all(m.heads % m.kv == 0 and m.width // m.heads in (64, 128) for m in specs)
    assert all(m.tokens * m.top_k % m.experts == 0 for m in specs if m.experts)
    jobs = [(device, *job) for device in cohort.DEVICES for job in cohort.jobs(device)]
    assert len(set(jobs)) == len(jobs) == 376
    for i, spec in enumerate(specs):
        boards = {d for d, m, _ in jobs if m == i}
        assert len(boards) == (4 if i < 4 else 1)
        for d in boards:
            assert {e for dev, m, e in jobs if dev == d and m == i} >= set(
                cohort.EFFORTS[:3]
            )
        assert data.fold(asdict(spec)) == data.fold(
            asdict(replace(spec, lengths=(512,), recipe="ordinary"))
        )
    assert {data.fold(asdict(spec)) for spec in specs} == {
        "train",
        "validation",
        "test",
    }


def test_controls():
    probe = {
        "arms": [{"config_id": i} for i in range(4)],
        "records": [
            {"arm": i, "eligible": True, "outcome": {"median_ms": [10, 11, 12, 8][i]}}
            for i in (2, 1, 0, 3, 3, 0, 1, 2)
        ],
    }
    assert data.contrast_times(probe) == [10, 11, 12, 8, -5]
    probe["records"][3]["eligible"] = False
    assert data.contrast_times(probe) == [None] * 5
    assert data.contrast_times({"error": "failed"}) == [None] * 5


def test_ingest_once(tmp_path):
    root = tmp_path / "5090-0"
    root.mkdir()
    spec = asdict(cohort.models()[0])
    manifest = {
        "queue": [[0, "quick"]],
        "device": root.name,
        "source": "rtx",
        "worker": "a",
        "uuid": "GPU-u",
        "models": [spec],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))

    def trial(i):
        return {
            "observation_id": str(i),
            "session_id": "s",
            "family": "f",
            "sequence": i,
            "strategy": "initial" if not i else "grouped_mutation",
            "config_id": str(i),
            "parent_config_id": "0" if i else None,
            "metadata": {},
            "config": {},
            "features": {},
            "elapsed_s": 1.0,
            "outcome": {
                "status": "ok",
                "median_ms": 10 - i,
                "metadata": {"sampling": {"collection": {"stationary": i != 2}}},
            },
        }

    row = {
        "model": 0,
        "device": root.name,
        "spec": spec,
        "schema": 1,
        "effort": "quick",
        "env": {"source": "rtx", "uuid": "u"},
        "policy": {},
        "replay_errors": [[0.0], [0.0]],
        "block_ms": [1],
        "total_s": 2,
        "peak_bytes": 4,
        "sessions": [],
        "contrasts": [],
        "winners": [],
        "observations": [trial(i) for i in range(3)],
    }
    p = root / "m000-quick.json.gz"
    cohort.write_gz(p, row)
    assert data.index(tmp_path) == data.index(tmp_path)
    db = sqlite3.connect(tmp_path / "dataset.sqlite")
    assert db.execute(
        "select best_observed_ms from prefixes order by trials_seen"
    ).fetchall() == [(10,), (9,), (9,)]
    assert db.execute("select count(*) from mutation_examples").fetchone() == (1,)
    db.close()
    cohort.write_gz(p, {**row, "peak_bytes": 5})
    with pytest.raises(ValueError, match="changed results"):
        data.index(tmp_path)
