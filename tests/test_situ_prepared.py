"""Whole-update tuning must not cross numerical policies or mix timing sessions."""

import json
from dataclasses import replace

import pytest

from benchmarks import tune_situ_prepared_layer as layer
from rtx.autotune import situ_prepared as tuner
from rtx.autotune.situ_binding import bind_situ_prepared

E32 = tuner.PreparedWorkload(4096, 512, 32, "adamw", 1)
E128 = tuner.PreparedWorkload(32768, 768, 128, "muon", 4)


def times(speed):
    return [[1 / v] * 4 for v in speed]


def test_legal_shapes():
    assert len(set(E32.candidates())) == 6
    assert len(E128.candidates()) == 2
    assert replace(E32, tokens=8192).candidates() == E32.candidates()
    for k, v in (
        ("optimizer", "muon"),
        ("hidden", 256),
        ("top_k", 8),
        ("tokens", 2048),
        ("depth", 4),
        ("width", 768),
    ):
        with pytest.raises(ValueError):
            replace(E32, **{k: v}).candidates()


@pytest.mark.parametrize(
    "speed,change",
    [
        ([1.5, 0.8, 0.8, 1.5], False),
        ([1.001] * 4, False),
        ([1.03, 1.02, 1.02, 0.99], True),
        ([0.98] * 4, False),
    ],
)
def test_selection(speed, change):
    a, b = E128.candidates()
    assert tuner.select({a: times([1] * 4), b: times(speed)})[0] == (b if change else a)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), False])
def test_invalid_measurement(bad):
    g = times([1] * 4)
    g[0][1] = bad
    with pytest.raises(ValueError):
        tuner.select({"p": g})


def test_pairs():
    for i in range(-1, 4):
        ps = E32.candidates()
        forward = list(layer.order(ps, i, False))
        reverse = list(layer.order(ps, i, True))
        for p in ps:
            assert forward.count(p) == reverse.count(p) == 4
            assert sum(j for j, x in enumerate(forward) if x == p) == 46
        assert forward[:6] == reverse[:6][::-1]


def test_persistence(tmp_path):
    ctx = tuner.KernelContext("test_prepared", 1, {"width": 768})
    plans = E128.candidates()
    store = tuner.JsonlTuningStore(tmp_path)

    def measure(ps):
        return {p: times([1 + i * 0.1] * 4) for i, p in enumerate(ps)}

    def run(c=ctx, fn=None):
        return tuner._search(c, plans, store, fn)

    with pytest.raises(LookupError):
        run()
    with pytest.raises(ValueError):
        run(fn=lambda ps: {ps[0]: times([1] * 4)})
    cold = run(fn=measure)
    assert cold.evaluated_trials == 2 and cold.config == plans[1]
    warm = run(fn=lambda _: pytest.fail("unexpected re-tuning"))
    assert warm.evaluated_trials == 0 and warm.config == cold.config
    assert cold.median_ms == warm.median_ms
    for c in (
        replace(ctx, kernel_revision=2),
        replace(ctx, device={"uuid": "new"}),
        replace(ctx, workload={"width": 512}),
    ):
        with pytest.raises(LookupError):
            run(c)
    p = store.observations_path
    rows = [json.loads(s) for s in p.read_text().splitlines()]
    for bad in (
        {"session_id": "other"},
        {"kernel_revision": 9},
        {"config_id": "wrong"},
        {"config": {"publication": "bad"}},
        {"outcome": {"status": "runtime_error"}},
    ):
        p.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[1] | bad) + "\n{")
        with pytest.raises(LookupError):
            run()
    assert run(fn=measure).config == cold.config and run().config == cold.config


def test_reproduce(tmp_path):
    from benchmarks import report_situ_prepared as report

    for path in report.ROOT.rglob("*.json"):
        dest = tmp_path / path.relative_to(report.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    rows = report.report(tmp_path)
    assert len(rows) == 28 and sum(r["chosen"] for r in rows) == 6
    for p in ("learning.csv", "schedules.csv", "resident.csv"):
        assert (tmp_path / p).read_bytes() == (report.ROOT / p).read_bytes()


@pytest.mark.parametrize("field", ["history", "scores", "repairs", "selection"])
def test_reject_incorrect_replay(tmp_path, field):
    from benchmarks import report_situ_prepared as report

    for name in ("adamw_cold.json", "adamw_722.json"):
        (tmp_path / name).write_bytes((report.ROOT / name).read_bytes())
    data = report.load(tmp_path / name)
    if field == "history":
        data["history"][2973][2] += 0.1
    if field == "scores":
        data["scores"][-1]["adjacent"][1] += 0.1
    if field == "repairs":
        data["repairs"] = [[101, 1]]
    if field == "selection":
        data["selection"]["config"]["publication"] = "unknown"
    (tmp_path / name).write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        report.model_rows(tmp_path, "adamw", False)


@pytest.mark.parametrize("advantage", [1.0, 1.001, 1.02])
def test_resident_binding(advantage):
    graphs = {p: object() for p in E32.candidates()}
    cached, other = E32.candidates()[-2:]
    resets = []
    winner, graph = bind_situ_prepared(
        E32,
        cached,
        graphs,
        measure=lambda: {
            p: times([advantage if p == other else 1] * 4) for p in graphs
        },
        reset=lambda: resets.append(1),
    )
    assert winner == (other if advantage > 1.002 else cached)
    assert graph is graphs[winner] and len(resets) == 2


def test_resident_failure():
    graphs = {p: object() for p in E32.candidates()}
    cached = E32.candidates()[0]
    resets = []

    def check(measure):
        with pytest.raises(ValueError):
            bind_situ_prepared(
                E32, cached, graphs, measure=measure, reset=lambda: resets.append(1)
            )

    check(dict)

    def reallocate():
        graphs[cached] = object()
        return {p: times([1] * 4) for p in graphs}

    check(reallocate)
    assert len(resets) == 4
    graphs[cached] = graphs[E32.candidates()[1]]
    check(lambda: pytest.fail("aliased states"))
    assert len(resets) == 4


@pytest.mark.parametrize("field", ["winner", "context_id", "cached", "device"])
def test_reject_invalid_binding_record(field):
    from benchmarks import report_situ_prepared as report

    folder = report.ROOT / "e32_4096_0"
    bound = report.load(folder / "bound.json")
    reload = report.load(folder / "reload.json")
    bound[field] = "invalid"
    with pytest.raises(AssertionError):
        report.resident_row(bound, reload, E32, 5, False)


def test_resolve_without_measuring(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    gpu = SimpleNamespace(
        device_index=0,
        uuid="home-test",
        capability=(12, 0),
        as_dict=lambda: {"uuid": "home-test"},
    )
    monkeypatch.setattr(tuner.DeviceFingerprint, "current", lambda: gpu)
    monkeypatch.setattr(tuner.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(tuner.torch.random, "fork_rng", lambda **kw: nullcontext())
    work = replace(E128, depth=8)
    first, second = work.candidates()

    def resolve(recipe="test"):
        return tuner.resolve_prepared_schedule(work, recipe=recipe, output_dir=tmp_path)

    assert resolve() == (first, False)
    assert not (tmp_path / "observations.jsonl").exists()
    with pytest.raises(tuner.PreparedCacheMiss):
        tuner.tune_situ_prepared(work, recipe="test", output_dir=tmp_path)
    with pytest.raises(ValueError):
        resolve("")
    tuner.tune_situ_prepared(
        work,
        recipe="test",
        output_dir=tmp_path,
        measure=lambda _: {first: times([1] * 4), second: times([1.1] * 4)},
    )
    evidence = tmp_path / "observations.jsonl"
    raw = evidence.read_bytes()
    assert resolve() == (second, True)
    assert resolve("other") == (first, False)
    assert evidence.read_bytes() == raw
    evidence.write_bytes(raw.splitlines(keepends=True)[0])
    assert resolve() == (first, False)
    monkeypatch.setattr(tuner.torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError):
        resolve()
