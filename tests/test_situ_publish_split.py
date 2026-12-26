"""Check split ownership, replay, autotuning and the optimizer boundary."""

import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import pytest
import torch
from test_situ_eden import gpu
from test_situ_published_grid import PLAN, SHAPE

from benchmarks.compare_situ_backward import ORDERS
from benchmarks.compare_situ_publish import inputs, summaries
from benchmarks.probe_situ_publish_split import prepare
from benchmarks.tune_situ_publish_split import case
from rtx.autotune.situ_published import (
    PublishedPreparation,
    _choices,
    tune_published_situ_preparation,
)
from rtx.experimental_situ_step import _published_grid, _published_peaks

ROOT = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/published"


def test_space():
    assert len(set(_choices())) == 10
    assert _choices()[0] == PublishedPreparation()
    for bad in (True, -1, 5, 0.5):
        with pytest.raises(ValueError):
            PublishedPreparation(early_quarters=bad)
    with pytest.raises(ValueError):
        PublishedPreparation(reverse=0)


@gpu
@pytest.mark.parametrize("reverse", [False, True])
@torch.no_grad()
def test_overlapping_replays(reverse):
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    live = []
    for s in streams:
        with torch.cuda.stream(s):
            (x, g, w, _), _, inv, _ = inputs(SHAPE)
            g = (
                torch.empty(g.numel() + 1, dtype=g.dtype, device=g.device)[1:]
                .view_as(g)
                .normal_()
            )
            peaks = summaries((g, w))
            args = (x, g, w, inv, peaks, PLAN, reverse)
            graphs = []
            for q in (4, 0, 1, 2, 3):
                prepare(*args, q)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=s):
                    out = prepare(*args, q)
                graphs.append((graph, out))
            live.append((s, args, graphs))
    for std in (0.0, 1e-23, 1.0, 0.02):
        for s, (x, g, w, inv, peaks, *_), graphs in live:
            with torch.cuda.stream(s):
                x.normal_()
                g.normal_(std=std)
                w.normal_(std=std)
                inv.copy_(torch.randperm(inv.numel(), device=x.device).view_as(inv))
                for a, b in zip(peaks, summaries((g, w)), strict=True):
                    a.copy_(b)
                for j, (graph, out) in enumerate(graphs):
                    for t in out:
                        t.view(torch.uint8).fill_(j + 5)
                    graph.replay()
        for s, _, graphs in live:
            with torch.cuda.stream(s):
                for _, out in graphs[1:]:
                    for a, b in zip(out, graphs[0][1], strict=True):
                        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    for s in streams:
        torch.cuda.current_stream().wait_stream(s)
    r, f = _published_peaks(x, *peaks, len(g), True)
    base = (x, g, w, r, f, inv, 256, 256, reverse)
    for tail in (
        (False, 2, ""),
        (True, 1, "bad"),
        (False, 4, "fma"),
        (False, 5, ""),
        (False, 0, "bad"),
    ):
        with pytest.raises(ValueError):
            _published_grid(*base, *tail)
    if reverse:
        torch.library.opcheck(_published_grid, (*base, False, 1, "fma"))
        torch.library.opcheck(_published_grid, (*base, True, 1, "fma"))
    # Independent ownership of the shared pair and the routed gate outputs.
    serial = _published_grid(*base, True)
    for early in (0, 1, 2, 3):
        joint = _published_grid(*base, True, early, "tma")
        routed = _published_grid(*base, False, early, "tma")
        assert len(joint) == 17 and len(routed) == 15
        for a, b in zip(joint, [*routed[:12], *serial[12:], *routed[12:]], strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
def test_tuning_cache(tmp_path):
    (x, g, w, v), ids, inv, _ = inputs(SHAPE)
    peaks = summaries((g, w))

    def tune(peaks):
        return tune_published_situ_preparation(
            x,
            g,
            w,
            (ids, v, inv),
            peaks,
            schedule=PLAN,
            max_trials=4,
            output_dir=tmp_path,
        )

    rng = torch.cuda.get_rng_state()
    cold = tune(peaks)
    assert cold.session_id != "cache"
    assert torch.equal(rng, torch.cuda.get_rng_state())
    warm = tune(peaks)
    assert warm.session_id == "cache" and warm.config == cold.config
    with pytest.raises(ValueError):
        tune(peaks[::-1])


def test_profile_evidence():
    traces = json.loads((ROOT / "trace.json").read_text())
    assert len(traces) == 6
    for i in (0, 3, 6):
        nv = traces[f"gate_pack_{i}_nv"]
        assert len(nv["spans_us"]) == 24
        assert len(traces[f"gate_pack_{i}_mx"]["nodes"]) == 5
        assert "scan_GatePrefix" in nv["nodes"][0]["kernel"]
        assert "StreamingSquareWeights" in nv["nodes"][5]["kernel"]
        gate, pack = nv["nodes"][4:6]
        assert median(pack["offset_us"]) < median(gate["offset_us"]) + median(
            gate["duration_us"]
        )


@pytest.mark.parametrize("gpu_id", [0, 1])
def test_search_evidence(gpu_id):
    def doc(name):
        return json.loads((ROOT / f"{name}{gpu_id}.json").read_text())

    search = doc("search")
    reload = doc("reload")
    paired = doc("pair")
    assert len({(d["device"], d["torch"]) for d in (search, reload, paired)}) == 1

    def index(d):
        return {r["index"]: r for r in d["rows"]}

    assert (
        set(index(search))
        == set(index(paired))
        == set(index(reload))
        == {0, 1, 3, 5, 6}
    )
    for i, row in index(search).items():
        shape, schedule = case(i)
        assert list(shape) == row["shape"] and asdict(schedule) == row["schedule"]
        assert index(reload)[i]["selected"] == row["selected"]
        assert index(reload)[i]["trials"] == []
        trials = row["trials"]
        assert len(trials) == 10
        assert all(t["outcome"]["status"] == "ok" for t in trials)
        assert set(_choices()) == {PublishedPreparation(**t["config"]) for t in trials}
        result = index(paired)[i]
        assert result["nv"] == row["schedule"] and result["selected"] == row["selected"]
        assert result["summary_bytes"] == 6 * shape[0] * shape[3]
        assert result["mx"]["family"] == "grouped_prepared"
        orders = [
            o.translate(str.maketrans("AB", "BA")) if gpu_id else o for o in ORDERS
        ]
        assert result["orders"] == orders
        assert ("nv_pair" in result) == (row["selected"] != result["control"])
        for key in ("mx", "nv"):
            if key + "_pair" not in result:
                continue
            pair = result[key + "_pair"]
            assert len(pair["groups"]) == 4
            for g, ratios, fb in zip(
                pair["groups"], pair["ratios"], pair["fb_ratios"], strict=True
            ):
                assert len(g[key]) == len(g["publish"]) == 4
                for j in range(4):
                    assert ratios[j] == median(x[j] for x in g[key]) / median(
                        x[j] for x in g["publish"]
                    )
                assert fb == median(x[0] + x[1] for x in g[key]) / median(
                    x[0] + x[1] for x in g["publish"]
                )
            assert pair["speedup"] == [
                1 / median(1 / x for x in c) for c in zip(*pair["ratios"], strict=True)
            ]
            assert pair["fb_speedup"] == 1 / median(1 / x for x in pair["fb_ratios"])


def test_scorecard():
    import csv

    from benchmarks.report_situ_publish_split import rows

    with (ROOT / "timings.csv").open() as f:
        records = list(csv.DictReader(f))
    assert records == [{k: str(v) for k, v in r.items()} for r in rows(ROOT)]
    for gpu_id in (0, 1):
        pressure = json.loads((ROOT / f"cold{gpu_id}.json").read_text())
        regular = json.loads((ROOT / f"pair{gpu_id}.json").read_text())
        assert pressure["device"] == regular["device"]
        control = next(r for r in regular["rows"] if r["index"] == 3)
        (cold,) = pressure["rows"]
        assert cold["traffic_bytes"] == 256 * 1024**2
        assert control["traffic_bytes"] == 0
        for key in ("selected", "control", "shape", "nv", "mx", "optimizer", "orders"):
            assert control[key] == cold[key]
