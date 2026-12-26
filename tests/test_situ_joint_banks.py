"""Dynamic bank scan and pack strategies must agree including both orientations."""

import pytest
import torch

from rtx.experimental_situ_moe import _JOINT_BANKS, _PARALLEL_BANKS, _overlap_square


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize(
    "n,e,k,d,panel",
    [(128, 4, 4, 256, 0), (7680, 36, 6, 768, 384), (4096, 64, 8, 1024, 512)],
)
@torch.no_grad()
def test_packed_layouts(n, e, k, d, panel):
    with torch.cuda.stream(torch.cuda.Stream()):
        x, g, w = [
            torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            for shape in [(n, d), (e, 256, d), (e, d, 128)]
        ]
        inv = torch.randperm(n * k, device="cuda").view(n, k)
        args = (x, g, w, panel, panel, True, True, 2048, True, False, True)
        for schedule in _JOINT_BANKS:
            mode, hint = schedule.split("_")
            params = (*args, hint == "stream", inv)
            _overlap_square(*params, joint_mode=mode)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                outputs = _overlap_square(*params, joint_mode=mode)
            for i, std in enumerate((0.0, 1e-23, 1.0, 0.02)):
                for t in (x, g, w):
                    t.normal_(std=std)
                    if i:
                        t.flatten()[-1] = -100 * std
                inv.copy_(torch.randperm(n * k, device="cuda").view_as(inv))
                ref = _overlap_square(*params)
                assert len(outputs) == 14
                for t in outputs:
                    t.view(torch.uint8).fill_(165)
                graph.replay()
                for j, (out, original) in enumerate(zip(outputs, ref, strict=True)):
                    assert torch.equal(
                        out.view(torch.uint8), original.view(torch.uint8)
                    ), (schedule, i, j)


@pytest.mark.parametrize(
    "c,e,d,k",
    [
        (512, 32, 512, 4),
        (1280, 36, 768, 6),
        (512, 64, 1024, 8),
        (256, 128, 768, 4),
        (2048, 128, 768, 4),
    ],
)
def test_training_candidates(c, e, d, k):
    from dataclasses import replace

    from rtx.autotune.situ_experts import _prep_neighbors, _serialize, _space
    from rtx.experimental_situ_moe import SiTUExpertSchedule

    options = {
        "expanded_rows": c * e,
        "channels": d,
        "routes": k,
        "weight_bytes": e * d * 384 * 2,
        "packed_x_bytes": c * e * d * 9 // 16,
        "rotation_size": 16,
        "square_weights": True,
        "scatter_eligible": True,
        "down_panels": (0, d // 2),
    }
    banks = _JOINT_BANKS + _PARALLEL_BANKS
    axes, plans = _space(c, 128, "hidden", **options)
    assert set(banks) <= set(axes["overlap_scan"])
    assert set(banks) <= {p.overlap_scan for p in plans[8:16]}
    for p in plans:
        if p.overlap_scan not in banks:
            continue
        assert (
            p.joint_scatter and p.scatter_input and p.grouped_scales and p.weights_first
        )
        assert SiTUExpertSchedule(**_serialize(p)) == p
        p.plan(rotation_size=16, square_weights=True)
        with pytest.raises(ValueError):
            replace(p, joint_scatter=False).plan(rotation_size=16, square_weights=True)
        with pytest.raises(ValueError):
            p.plan(rotation_size=16, square_weights=True, fixed_weight_scale=True)
    parent = next(p for p in plans if p.joint_scatter)
    for p in _prep_neighbors(parent):
        assert (
            replace(
                p, overlap_scan=parent.overlap_scan, joint_scatter=parent.joint_scatter
            )
            == parent
        )
    for changed in ({"fixed_weight_scale": True}, {"scatter_eligible": False}):
        other, _ = _space(c, 128, "hidden", **(options | changed))
        assert set(banks).isdisjoint(other.get("overlap_scan", ()))


@pytest.mark.parametrize("gpu", [0, 1])
def test_paired_evidence(gpu):
    import json
    from pathlib import Path
    from statistics import median

    from benchmarks.compare_situ_backward import ORDERS
    from rtx.autotune.situ_experts import _prep_neighbors
    from rtx.experimental_situ_moe import SiTUExpertSchedule

    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep"

    def records(name):
        obj = json.loads((root / f"{name}{gpu}.json").read_text())
        rows = {r["index"]: r for r in obj["rows"]}
        assert len(rows) == len(obj["rows"])
        return rows

    search = records("search")
    pairs = records("paired")
    full = records("full-search")
    reuse = records("full-reload")
    assert set(search) == set(pairs) == {0, 1, 3, 5, 6}
    assert set(full) == set(reuse) == {3, 5}
    for i, row in full.items():
        assert reuse[i]["trials"] == [] and reuse[i]["selected"] == row["selected"]
        assert len(row["trials"]) == 16
        assert all(t["outcome"]["status"] == "ok" for t in row["trials"])
        assert set(_JOINT_BANKS) <= {t["config"]["overlap_scan"] for t in row["trials"]}
    for i, row in search.items():
        # Revision 34 measured the complete pre-concurrency space.
        plans = [
            p
            for p in _prep_neighbors(SiTUExpertSchedule(**row["base"]))
            if not p.overlap_scan.startswith("parallel_")
        ]
        assert len(row["trials"]) == len(plans)
        assert {SiTUExpertSchedule(**t["config"]) for t in row["trials"]} == set(plans)
        assert all(t["outcome"]["status"] == "ok" for t in row["trials"])
        assert pairs[i]["prior"] == row["base"]
        assert pairs[i]["selected"] == (pairs[i]["nv"] == row["selected"])
        assert pairs[i]["selected"] == (row["selected"] != row["base"])
    extra = [] if gpu else [records("full-paired")[5]]
    for i, row in full.items():
        timing = extra[0] if extra and i == 5 else pairs[i]
        assert row["selected"] == timing["nv"]
    for row in (*pairs.values(), *extra):
        assert row["mx"]["family"] == "grouped_prepared"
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
