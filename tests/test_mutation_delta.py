import json
import sqlite3

import pytest

from benchmarks.index_interactions import SCHEMA
from benchmarks.mutation_delta import delta


def add_search(db, name, fold):
    db.execute(
        "INSERT INTO runs(run,device,fold,spec,digest) VALUES(?,'5090-0',?,'{}',?)",
        (name, fold, name),
    )
    db.execute(
        """INSERT INTO searches(run,session,family,winner,context,confirmation)
        VALUES(?,?,'balanced_routing','w','{"workload":{"m":8192}}','{}')""",
        (name, name),
    )
    for idx, key in enumerate(("p", "w")):
        db.execute(
            """INSERT INTO trials(session,config_id,config,eligible,median_ms)
            VALUES(?,?,?,1,?)""",
            (
                name,
                key,
                json.dumps(
                    {
                        "quota_threads": 128 * (idx + 1),
                        "quota_cache_items": 4 * (idx + 1),
                    }
                ),
                2 - idx,
            ),
        )


def test_append_only_delta_uses_only_new_training_sessions():
    prev = sqlite3.connect(":memory:")
    prev.executescript(SCHEMA)
    add_search(prev, "first", "train")
    prev.commit()
    current = sqlite3.connect(":memory:")
    prev.backup(current)
    assert delta(current, prev) == []
    add_search(current, "fresh", "train")
    add_search(current, "reserved", "test")
    assert [c["run"] for c in delta(current, prev)] == ["fresh"]
    current.execute("UPDATE runs SET digest='changed' WHERE run='first'")
    with pytest.raises(ValueError, match="changed"):
        delta(current, prev)
