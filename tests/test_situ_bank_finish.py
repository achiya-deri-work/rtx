"""Validate independent histories, replay, exceptional ranges and publication order."""

from types import SimpleNamespace

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.situ_bank_finish import Banks, Publication


@pytest.mark.parametrize("n,chunk", [(0, 0), (8, 1), (12, 4), (5, 0), (4096, -1)])
def test_reject_bad_coverage(n, chunk):
    with pytest.raises(ValueError):
        Publication(n, chunk)


def banks(device, n, chunk, depth=4):
    t = torch.ones(1, device=device)
    writers = [
        SimpleNamespace(
            master=t,
            next=t * (i + 1),
            outer=t * (i + 2),
            peaks=t.new_empty(n * (2 - i % 2) + 1),
        )
        for i in range(2 * depth)
    ]
    state = Banks(writers, chunk)
    for i, w in enumerate(writers):
        assert (
            w.next.item() == i + 1
            and w.outer.item() == i + 2
            and w.peaks.data_ptr() % 16 == 0
        )
    return writers, state


def test_alignment():
    banks("cpu", 12288, 1024)
    banks("cpu", 49152, 2048)


@gpu
@pytest.mark.parametrize("n,chunk", [(12288, 1024), (49152, 2048), (49152, 0)])
@pytest.mark.parametrize("depth", [4, 8])
def test_publish(n, chunk, depth):
    jobs = []
    for i in range(2):
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            writers, state = banks("cuda", n, chunk, depth)
            state.peaks.fill_(0.5)
            state.publish()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                state.publish()
            jobs.append((s, writers, state, graph))
    for step in range(4):
        for j, (s, writers, state, graph) in enumerate(jobs):
            with torch.cuda.stream(s):
                state.peaks.fill_(float("nan"))
                for i, w in enumerate(writers):
                    w.peaks[:-1].zero_()
                    w.next.fill_(1 if step == 1 and (i + j) % 2 else 100)
                    w.peaks[0 if step % 2 else -2] = (
                        0 if step == 0 else 10 * i + step + 3 + j
                    )
                graph.replay()
        for j, (s, writers, state, graph) in enumerate(jobs):
            s.synchronize()
            for i, w in enumerate(writers):
                assert w.violation.item() == int(step >= 1 and (i + j) % 2)
                old = 1 if step == 1 and (i + j) % 2 else 100
                assert torch.equal(w.outer, w.outer.new_tensor([old]) * (1 / 768))
                assert (
                    w.next.item()
                    == torch.tensor(
                        1e-20 if step == 0 else 10 * i + step + 3 + j,
                        dtype=torch.float32,
                    ).item()
                )
                assert not state.flags[i, 1:].any()


@pytest.mark.parametrize("reverse", [False, True])
def test_interleaving(reverse):
    from benchmarks import compare_situ_bank_finish as model
    from benchmarks import compare_situ_e32_pack as layer

    for g, pattern in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        if reverse:
            pattern = pattern.translate(str.maketrans("AB", "BA"))
        for task in (layer, model):
            sequence = list(task.order(g, reverse))
            for base in task.KEYS[:2]:
                assert (
                    "".join(
                        "A" if k == base else "B"
                        for k in sequence
                        if k in (base, "grouped")
                    )
                    == pattern
                )


def test_model_audit(tmp_path):
    import json

    from benchmarks import report_situ_bank_finish as r

    root = r.trial.ROOT
    for name in ("resume0.json", "resume1.json"):
        (tmp_path / name).write_bytes((root / name).read_bytes())
    for opt in ("adamw", "muon"):
        path = root / f"{opt}.json"
        (tmp_path / path.name).write_bytes(path.read_bytes())
    r.report(tmp_path, archive=True)
    for name in ("ratios.csv", "timings.csv"):
        assert (tmp_path / name).read_bytes() == (root / name).read_bytes()
    d = json.loads((root / "adamw.json").read_text())
    d["history"]["grouped"][499][0] += 0.01
    with pytest.raises(AssertionError):
        r.audit(d, "adamw", archive_root=tmp_path)


@pytest.mark.parametrize("pair", [True, False])
def test_e32_reports(tmp_path, pair):
    from benchmarks import report_situ_e32_pack as r

    root = r.pair.ROOT if pair else r.task.ROOT
    for p in root.glob("*.json"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    r.report(tmp_path, archive=True)
    for name in ["timing"] if pair else ["timing", "common", "optimizer", "clipping"]:
        p = root / f"{name}.csv"
        assert (tmp_path / p.name).read_bytes() == p.read_bytes()


def test_archive_and_live_sources_are_separate(tmp_path):
    import json

    from benchmarks import report_situ_bank_finish as r

    obj = r.archived(r.trial.ROOT, "adamw.json")
    obj["sources"]["benchmarks/situ_bank_finish.py"] = "changed"
    (tmp_path / "adamw.json").write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Changed historical"):
        r.archived(tmp_path, "adamw.json")
    with pytest.raises(AssertionError):
        r.audit(obj, "adamw")
