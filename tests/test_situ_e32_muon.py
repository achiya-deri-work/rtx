"""Compare E32 grouped and independent writer updates to Torch's matrix iteration."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_e32_muon as muon


@gpu
@pytest.mark.parametrize("idx", [5, 0])
@torch.no_grad()
def test_e32_muon_writer(idx):
    with torch.cuda.stream(torch.cuda.Stream()):
        tr = muon.layer.writers.screen.trace.transfer
        plan = tr.plans(idx)["nv"]
        initial = muon.base.pub.inputs(tr.CASES[idx])[0][1:3]
        ref = muon.base.pub.Update([t.clone() for t in initial], "muon", False)
        arms = [
            writer(initial, plan, "staged") for writer in (muon.PerBank, muon.Grouped)
        ]
        grads = [torch.empty_like(t) for t in initial]
        graphs = []
        for arm in arms:
            arm(initial)
            arm.restore(initial)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                norm = arm(grads)
            graphs.append((g, norm))
        expected = [
            muon.base.RoutedWriter(t, i == 0, "staged", p)
            for i, (t, p) in enumerate(
                zip(initial, (plan.dx_panel, plan.down_panel), strict=True)
            )
        ]
        for scale in (0.01, 1e-11, 0.0, 0.003):
            for grad in grads:
                grad.normal_(std=scale)
                grad[0].zero_()
            prev = [p.abs().amax().float() * (1 / 768) for p in ref.params]
            norm = ref(grads)
            for i, b in enumerate(expected):
                b.outer.copy_(prev[i])
                b.encode(ref.params[i])
            for arm, (graph, reported) in zip(arms, graphs, strict=True):
                graph.replay()
                assert torch.equal(norm, reported)
                for i, w in enumerate(arm.banks):
                    assert torch.equal(w.master, ref.masters[i])
                    assert torch.equal(w.m, ref.first[i])
                    assert torch.equal(w.outer, prev[i].view(1))
                    assert torch.equal(
                        w.next, ref.params[i].abs().amax().float().view(1)
                    )
                    assert not w.violation.item()
                    for x, y in zip(w.layouts, expected[i].layouts, strict=True):
                        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
        for arm, (graph, _) in zip(arms, graphs, strict=True):
            arm.banks[0].next.mul_(0.01)
            graph.replay()
            assert arm.banks[0].violation.item() and not arm.banks[1].violation.item()
            arm.restore(initial)
            assert not arm.banks[0].violation.item()


def test_independent_muon_context():
    from dataclasses import asdict, replace

    from benchmarks import train_situ_bound_muon as task

    for tokens in (4096, 8192):
        work = task.workload(tokens)
        adam = task.tune.PreparedWorkload(tokens, 512, 32, "adamw", 1)
        assert work.candidates() == adam.candidates()
        assert task.tune.stable_id(asdict(work)) != task.tune.stable_id(asdict(adam))
        for field, value in (
            ("optimizer", "adamw"),
            ("optimizer", "muon"),
            ("depth", 2),
            ("width", 768),
            ("tokens", 2048),
            ("experts", 64),
            ("top_k", 2),
            ("hidden", 256),
        ):
            with pytest.raises(ValueError):
                replace(work, **{field: value}).candidates()


@pytest.mark.parametrize("bad", ["winner", "cache", "measurement", "source", "device"])
def test_reject_changed_selection(bad):
    from benchmarks import report_situ_bound_muon as report

    path = report.ROOT / "4096"
    cold, hot = [report.load(path / f"{k}.json") for k in ("cold", "setup")]
    if bad == "winner":
        hot["setup"][0]["winner"] = "invalid"
    elif bad == "cache":
        hot["selection"]["context_id"] = "adam"
    elif bad == "measurement":
        sample = hot["setup"][0]
        sample["samples"][sample["cached"]][1][1] = -1
    else:
        hot["device" if bad == "device" else "sources"] = None
    with pytest.raises((AssertionError, ValueError)):
        list(report.validate(cold, hot, 4096))


def test_confirmation_cannot_select():
    from benchmarks import report_situ_bound_muon as report

    path = report.ROOT / "8192"
    cold, hot = [report.load(path / f"{k}.json") for k in ("cold", "setup")]
    orig = list(report.validate(cold, hot, 8192))
    row = hot["setup"][0]
    other = next(k for k in row["confirm"] if k != row["winner"])
    row["confirm"][other] = [[1e-3] * 4] * 4
    changed = list(report.validate(cold, hot, 8192))
    assert orig[0]["selected"] == changed[0]["selected"] != changed[0]["confirm_best"]
    assert changed[0]["regret_pct"] > 100


@pytest.mark.parametrize("field", ["hashes", "init", "history", "rng"])
def test_mismatched_adam_control(field):
    from benchmarks import report_situ_bound_muon as report

    trial = report.load(report.ROOT / "4096" / "731.json")
    prior = report.load(report.audit.ROOT / "4096" / "731.json")
    if field == "hashes":
        prior["hashes"][0] = "03" * 32
    elif field == "init":
        for k in ("selected", "reference", "mx"):
            prior[k]["init"] = "11" * 32
    elif field == "history":
        prior["mx"]["history"][0][0] += 1e-7
    else:
        prior["mx"]["records"][-1]["rng"] = "75" * 32
    with pytest.raises(AssertionError):
        list(report.paired(trial, prior, 4096, 731, False))


def test_reproduction(tmp_path):
    from benchmarks import report_situ_bound_muon as report

    for t in report.audit.POOLS:
        (tmp_path / str(t)).symlink_to(
            (report.ROOT / str(t)).resolve(), target_is_directory=True
        )
    rows = report.report(tmp_path)
    assert len(rows) == 8
    for row in rows:
        assert row["effect_loss"] == pytest.approx(
            row["delta_loss"] - row["adam_delta_loss"]
        )
        assert row["effect_pp"] == pytest.approx(row["delta_pp"] - row["adam_delta_pp"])
    for f in ("index.html", "summary.csv", "scores.csv", "selections.csv", "norms.csv"):
        assert (tmp_path / f).read_bytes() == (report.ROOT / f).read_bytes()


def test_routed_norm_groups():
    from benchmarks import report_situ_bound_muon as report

    history = [[0, 0, 0.5, *([0.2] * 6)] for _ in range(1000)]
    history[500][3] = 1.1
    history[501][8] = 1.2
    history[700][2] = 1.5
    row = {"seed": 731, "mx": {"history": history}, "selected": {"history": history}}
    windows = list(report.norm_windows(row, 4096, "expert_muon"))
    assert len(windows) == 20
    assert windows[5]["routed_above_one"] == 2
    assert windows[5]["other_above_one"] == 0
    assert windows[7]["other_above_one"] == 1
    assert windows[7]["routed_above_one"] == 0
    assert windows[5]["block_5_mean"] == pytest.approx(0.21)
