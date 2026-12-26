"""Down-bank preparation can run on an independent stream during gate/up."""

from dataclasses import replace

import pytest
import torch

from benchmarks.compare_situ_gate_pack import plans
from rtx.experimental_situ_moe import _overlap_square


@pytest.mark.parametrize("idx", [0, 1, 3, 5, 6])
def test_policy(idx):
    _, _, candidate = plans(idx)
    candidate.plan(rotation_size=16, square_weights=True)
    for flag in ("weights_first", "joint_scatter", "grouped_scales", "scatter_input"):
        with pytest.raises(ValueError):
            replace(candidate, **{flag: False}).plan(
                rotation_size=16, square_weights=True
            )
    with pytest.raises(ValueError):
        candidate.plan(rotation_size=16, square_weights=True, fixed_weight_scale=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("gate", ["register", "fma", "tma", "pingpong"])
@torch.no_grad()
def test_concurrent_capture(gate):
    from rtx.experimental_situ_eden import _product

    def make():
        x = torch.empty(512 * 512 + 1, device="cuda", dtype=torch.bfloat16)[1:].view(
            512, 512
        )
        g = x.new_empty(4, 256, 512)
        w = x.new_empty(4, 512, 128)
        inv = torch.randperm(1024, device=x.device).view(512, 2)
        for t in (x, g, w):
            t.normal_(std=0.02)
        return (
            x,
            g,
            w,
            256,
            256,
            True,
            True,
            2048,
            True,
            False,
            True,
            gate != "fma",
            inv,
        )

    streams = [torch.cuda.Stream() for _ in range(2)]
    cases = []
    for stream in streams:
        with torch.cuda.stream(stream):
            args = make()
            _overlap_square(*args, concurrent_gate=gate)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = _overlap_square(*args, concurrent_gate=gate)
            cases.append((stream, args, graph, out))
    for scale in (0.0, 1.0, 1e-23, 0.02):
        for stream, args, graph, out in cases:
            with torch.cuda.stream(stream):
                for t in args[:3]:
                    t.normal_(std=scale)
                inv = args[-1]
                inv.copy_(torch.randperm(inv.numel(), device=inv.device).view_as(inv))
                for t in out:
                    t.view(torch.uint8).fill_(165)
                graph.replay()
        for stream, args, graph, out in cases:
            with torch.cuda.stream(stream):
                orig = _overlap_square(*args)
                orig.extend(
                    _product(
                        orig[10],
                        orig[2],
                        orig[11],
                        orig[3],
                        orig[1][:2],
                        [orig[12]],
                        "gate_" + gate + "_row",
                        16,
                        experts=4,
                    )
                )
                assert len(out) == len(orig) == 17
                for j, (t, u) in enumerate(zip(out, orig, strict=True)):
                    assert torch.equal(t.view(torch.uint8), u.view(torch.uint8)), j
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    if gate == "tma":
        torch.library.opcheck(_overlap_square, (*cases[0][1], False, "", gate))


@pytest.mark.parametrize("gpu", [0, 1])
def test_search_evidence(gpu):
    import json
    from dataclasses import asdict
    from pathlib import Path
    from statistics import median

    from benchmarks.compare_situ_backward import ORDERS
    from rtx.experimental_situ_moe import (
        _JOINT_BANKS,
        _PARALLEL_BANKS,
        SiTUExpertSchedule,
    )

    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/gate"
    docs = [
        json.loads((root / f"{name}{gpu}.json").read_text())
        for name in ("gatepack", "gatepair", "search", "reload", "extras")
    ]
    assert len({(doc["device"], doc["torch"]) for doc in docs}) == 1
    assert all(doc["reverse"] == bool(gpu) for doc in (*docs[:2], docs[-1]))
    probes, pairs, search, reload, extras = [
        {tuple(r["shape"]): r for r in doc["rows"]} for doc in docs
    ]
    assert probes.keys() == pairs.keys() == search.keys() == reload.keys()
    assert {r["index"] for r in pairs.values()} == {0, 1, 3, 5, 6}
    assert extras.keys() == {
        key
        for key, pair in pairs.items()
        if search[key]["selected"] not in (pair["prior"], pair["nv"])
    }
    for shape, row in pairs.items():
        expected, base, candidate = plans(row["index"])
        assert shape == tuple(expected)
        assert row["prior"] == asdict(base)
        assert row["nv"] == asdict(candidate)
        assert row["mx"]["family"] == "grouped_prepared"
        assert set(row["checks"]) == {"mx", "prior", "nv"}
        samples = probes[shape]["us"]
        assert set(samples) == {"warm", "sweep"}
        for times in samples.values():
            assert set(times) == {
                "base",
                "serial",
                "early_gate",
                "early_pack",
                "late_gate",
                "late_pack",
                "mixed",
            }
            assert all(len(v) == 24 and min(v) > 0 for v in times.values())
        trials = search[shape]["trials"]
        assert len(trials) == 16
        assert all(
            t["outcome"]["status"] == "ok" and str(t["kernel_revision"]) == "35"
            for t in trials
        )
        configs = {SiTUExpertSchedule(**t["config"]) for t in trials}
        assert len(configs) == 16
        assert set(_JOINT_BANKS + _PARALLEL_BANKS) <= {p.overlap_scan for p in configs}
        assert SiTUExpertSchedule(**search[shape]["selected"]) in configs
        assert search[shape]["selected"] == reload[shape]["selected"]
        assert reload[shape]["trials"] == []
    for shape, row in extras.items():
        assert row["nv"] == search[shape]["selected"]
        assert row["prior"] == pairs[shape]["prior"]
        assert row["mx"] == pairs[shape]["mx"]
    for row in (*pairs.values(), *extras.values()):
        assert set(row["pairs"]) == {"mx", "prior"}
        for key, pair in row["pairs"].items():
            assert pair["replays_per_sample"] == 16
            labels = ("nv", key) if gpu else (key, "nv")
            for order, group, ratios in zip(
                ORDERS, pair["groups"], pair["ratios"], strict=True
            ):
                assert [r[0] for r in group] == [labels[c == "B"] for c in order]
                assert len(ratios) == 3
                for j, speed in enumerate(ratios, 1):
                    assert speed == median(r[j] for r in group if r[0] == key) / median(
                        r[j] for r in group if r[0] == "nv"
                    )
            assert pair["speed"] == [
                1 / median(1 / s for s in col)
                for col in zip(*pair["ratios"], strict=True)
            ]
