import json

from benchmarks.mutation_dashboard import Feed, collect


def write_case(root, seed, times, reverse=False):
    edits = [["threads", 128], ["shards", 16]]
    ids = list("abcd")
    if reverse:
        edits.reverse()
        ids[1:3] = ids[1:3][::-1]
    replay = {
        "seed": seed,
        "env": {"source": "s", "uuid": "gpu1", "gpu": "5090"},
        "plan": {
            "ids": ids,
            "edits": edits,
            "configs": {
                "a": {"threads": 64, "shards": 4},
                "b": {"threads": 128, "shards": 4},
                "c": {"threads": 64, "shards": 16},
                "d": {"threads": 128, "shards": 16},
            },
        },
        "records": [
            {
                "cid": cid,
                "eligible": True,
                "outcome": {"median_ms": times[cid], "status": "ok"},
            }
            for cid in "abcddcba"
        ],
    }
    (root / f"case-000-{seed}.json").write_text(json.dumps(replay))


def test_refresh_requires_distinct_seeds_and_counts_one_workload(tmp_path):
    c = {
        "winner": "d",
        "parent": "a",
        "source": "s",
        "model": 53,
        "session": "j",
        "family": "balanced_routing",
        "method": "neighbor",
        "context": {"workload": {"m": 8192}},
    }
    (tmp_path / "cases.json").write_text(json.dumps([c]))
    feed = Feed(tmp_path)
    assert not json.loads(feed.read())["rules"]
    times = {"a": 10, "b": 8, "c": 9, "d": 7}
    write_case(tmp_path, 11, times)
    assert json.loads(feed.read())["rules"][0]["status"] == "screen"
    write_case(tmp_path, 17, times, reverse=True)
    report = json.loads(feed.read())
    assert report["comparisons"] == 2
    assert len(report["rules"]) == 1
    rule = report["rules"][0]
    assert rule["verified"] == 1 and rule["status"] == "confirmed"
    assert rule["shapes"][0]["local"] is None
    write_case(tmp_path, 21, {**times, "d": 8.1})
    assert json.loads(feed.read())["rules"][0]["status"] == "miss"


def test_invalid_replay_excluded(tmp_path):
    (tmp_path / "cases.json").write_text("[{}]")
    (tmp_path / "case-000-42.json").write_text('{"invalid":"unstable"}')
    result = collect(tmp_path)
    assert not result["rules"]
    assert result["invalid"] == [["case-000-42", "unstable"]]


def test_confirmation_and_strong_thresholds(tmp_path):
    from benchmarks.rank_mutations import summarize

    case = {
        "winner": "d",
        "parent": "a",
        "source": "s",
        "model": 53,
        "session": "j",
        "family": "balanced_routing",
        "method": "neighbor",
        "context": {"workload": {"m": 8192}},
    }
    (tmp_path / "cases.json").write_text(json.dumps([case]))
    times = {"a": 120, "b": 102, "c": 105, "d": 100}
    write_case(tmp_path, 11, times)
    write_case(tmp_path, 17, times, reverse=True)
    for control, expected, strong in [(102, 1, 1), (101.5, 1, 0), (101.499, 0, 0)]:
        write_case(tmp_path, 17, {**times, "b": control}, reverse=True)
        (rule,) = collect(tmp_path)["rules"]
        (rank,) = summarize([tmp_path])["ranked"]
        assert rule["verified"] == rank["repeated_shapes"] == expected
        assert rule["strong"] == rank["strong_shapes"] == strong


def test_incremental_wave_does_not_pool_seeds_across_gpus(tmp_path):
    case = {
        "winner": "d",
        "parent": "a",
        "source": "s",
        "model": 53,
        "session": "j",
        "family": "balanced_routing",
        "method": "neighbor",
        "context": {"workload": {"m": 8192}},
    }
    (tmp_path / "cases.json").write_text(json.dumps([case]))
    times = {"a": 120, "b": 102, "c": 105, "d": 100}
    write_case(tmp_path, 11, times)
    feed = Feed(tmp_path)
    assert len(json.loads(feed.read())["rules"]) == 1
    wave = tmp_path / "waves" / "next"
    wave.mkdir(parents=True)
    (wave / "cases.json").write_text(json.dumps([case]))
    write_case(wave, 17, times)
    path = wave / "case-000-17.json"
    path.write_text(path.read_text().replace("gpu1", "gpu0"))
    result = json.loads(feed.read())
    assert result["waves"] == [{"name": "next", "screened": 1, "total": 1}]
    assert result["devices"]["gpu0"]["comparisons"] == 1
    assert [r["status"] for r in result["rules"]] == ["screen", "screen"]
