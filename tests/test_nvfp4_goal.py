"""Comparisons must clear both thresholds in every paired group."""

import pytest

from benchmarks.score_nvfp4_goal import coverage, score


def measured(label, shape, fwd, bwd, **metadata):
    # One graph replay per mock observation. NVFP4 takes 1 ms per phase.
    row = {
        "shape": shape,
        "groups": [
            [("mx", fwd, bwd, fwd + bwd), ("nv", 1, 1, 2)] * 4 for _ in range(4)
        ],
        "speedup": (fwd, bwd, (fwd + bwd) / 2),
    }
    return list(score(label, row | metadata))


@pytest.mark.parametrize("name", ("projtuned", "projwidebase0", "pairedpack5090"))
def test_projection_target(name):
    f, b, joint = measured(name, (8192, 768, 768), 1.4, 1.25)
    assert (f["target"], b["target"], joint["target"]) == (1.35, 1.2, None)
    assert b["groups_at_target"] == 4


def test_single_schedule_and_no_rounding_up():
    shape = (4096, 512, 1280)
    rows = measured("dense", shape, 1.2, 1.5)
    rows += measured("densewide", shape, 1.6, 1.349999)
    rows += measured("denserng", shape, 1.7, 1.5)
    (summary,) = coverage(rows)
    assert summary["study"] == "densewide"
    assert summary["backward"] == 1.35
    assert not summary["pass_both"]


def test_projection_wide_stores_require_registered_option_and_consistent_order():
    shape = (16384, 768, 768)
    study = "projection_stores/regstore"
    cfg = {"nv": {"wide_store": True, "k128": False}, "reverse": False}
    for invalid in (
        {"reverse": True},
        {"nv": {"wide_store": True, "k128": True}},
        {"nv": {}},
    ):
        with pytest.raises(ValueError, match="K256"):
            measured(study + "0", shape, 1.4, 1.3, **(cfg | invalid))
    rows = measured("projwidebase0", shape, 1.3, 1.5)
    rows += measured(study + "0", shape, 1.4, 1.3, **cfg)
    rows += measured(study + "1", shape, 1.4, 1.19, **cfg)
    (item,) = coverage(rows)
    assert item["study"] == study + "0" and not item["pass_both"]


def test_routed_tokens_and_marginal_miss():
    rows = measured("expertwide", (64, 1024, 8, 1024, 128), 1.56, 1.55)
    rows[0]["groups_at_target"] = 3
    (summary,) = coverage(rows)
    assert summary["tokens"] == 8192
    assert not summary["pass_both"]


def test_second_board_can_veto_a_marginal_winner():
    shape = (16384, 768, 768)
    original = measured("projwidebase0", shape, 1.38, 1.8)
    repeat = measured("projwidebase1", shape, 1.351, 1.8)
    repeat[0]["groups_at_target"] = 3
    (summary,) = coverage(original + repeat)
    assert summary["repeat_forward_groups"] == 3
    assert not summary["pass_both"]


def test_latest_grouped_scatter_supersedes_older_run():
    shape = (128, 256, 4, 768, 128)
    prior = measured("expertorder", shape, 1.36, 1.55)
    row = {
        "shape": shape,
        "groups": [[("mx", 1, 3, 4), ("grouped", 1, 2, 3)] * 4 for _ in range(4)],
        "speedup": (1, 1.5, 4 / 3),
    }
    (summary,) = coverage(prior + list(score("scatter_5090_mx", row)))
    assert summary["study"] == "scatter_5090_mx"
    assert not summary["pass_both"]


def test_gate_exchange_uses_mx_control():
    row = {
        "logical": True,
        "stages": 3,
        "shape": (32, 512, 4, 512, 128),
        "pairs": {
            "original": {},
            "mx": {
                "groups": [
                    [("mx", 1, 1, 2), ("register", 1, 1, 2)] * 4 for _ in range(4)
                ],
                "speedup": (1, 1, 1),
            },
        },
    }
    label = "gate_exchange/prod0b"
    (summary,) = coverage(list(score(label, row)))
    assert summary["tokens"] == 4096 and not summary["pass_both"]
    with pytest.raises(ValueError, match="logical"):
        list(score(label, {**row, "logical": False}))


def test_overlap_requires_locked_consistent_order():
    shape = (128, 256, 4, 768, 128)
    record = {
        "shape": shape,
        "nv": {"weights_first": True, "overlap_scan": "down"},
        "choice": "d1_2048",
        "locked": True,
        "registered": True,
        "groups": [[("mx", 1.4, 1.4, 2.8), ("nv", 1, 1, 2)] * 4 for _ in range(4)],
        "speedup": (1.4, 1.4, 1.4),
    }
    for change in ({"choice": "g1_2048"}, {"locked": False}, {"registered": False}):
        with pytest.raises(ValueError, match="locked"):
            list(score("overlap/or0", record | change))
    rows = list(score("overlap/or0", record))
    rows += measured(
        "overlap/or1",
        shape,
        1.349,
        1.5,
        nv=record["nv"],
        choice=record["choice"],
        locked=True,
        registered=True,
    )
    rows += measured("gradient_tiles/dydirect0", shape, 1.4, 1.5)
    (item,) = coverage(rows)
    assert item["study"] == "overlap/or0" and not item["pass_both"]


@pytest.mark.parametrize(
    "label,choice,suffix,message",
    [
        ("bank_scales/blockreg", "registered", "cta", "block maximum"),
        ("retention/evreg", "stream", "stream", "streaming pack"),
    ],
)
def test_packing_comparisons_require_registered_schedule_with_both_controls(
    label, choice, suffix, message
):
    shape = (36, 1280, 6, 768, 128)
    metadata = {
        "choice": choice,
        "nv": {"weights_first": True, "overlap_scan": "gate_" + suffix},
        "checks": {"base": [], choice: [], "mx": []},
    }
    for invalid in (
        {"choice": "cta4"},
        {"checks": {"mx": []}},
        {"nv": {"weights_first": True, "overlap_scan": "down_" + suffix}},
    ):
        with pytest.raises(ValueError, match=message):
            measured(label + "0", shape, 1.4, 1.6, **(metadata | invalid))
    rows = measured(label + "0", shape, 1.4, 1.6, **metadata)
    rows += measured(label + "1", shape, 1.3499, 1.7, **metadata)
    (summary,) = coverage(rows)
    assert not summary["pass_both"] and summary["tokens"] == 7680


def test_fma_panel_qualification():
    nv = {
        "gate": "fma",
        "wide_down": True,
        "down_panel": 384,
        "overlap_scan": "gate_cta",
    }
    meta = {"checks": {"base": [], "fma": [], "mx": []}, "choice": "fma", "nv": nv}
    shape = (36, 1280, 6, 768, 128)
    for wrong in (
        {"gate": "tma"},
        {"wide_down": False},
        {"fixed_weight_scale": True},
        {"down_panel": 0},
    ):
        with pytest.raises(ValueError, match="registered FMA"):
            measured("fma_panels/freg0", shape, 1.4, 1.7, **(meta | {"nv": nv | wrong}))
    rows = measured("fma_panels/freg0", shape, 1.34, 1.7, **meta)
    rows += measured("fma_panels/freg1", shape, 1.38, 1.7, **meta)
    (item,) = coverage(rows)
    assert not item["pass_both"]
    rows += measured("fma_panels/freg0", (128, 256, 4, 768, 128), 1.4, 1.9, **meta)
    assert list(coverage(rows)) == [item]


def test_joint_scatter_requires_both_boards_and_controls():
    shape = (36, 1280, 6, 768, 128)
    plan = {
        "joint_scatter": True,
        "weights_first": True,
        "grouped_scales": True,
        "scatter_input": True,
        "overlap_scan": "gate_cta",
    }
    metadata = {
        "nv": plan,
        "choice": "joint",
        "checks": {"base": [], "joint": [], "mx": []},
        "incumbent": {"groups": [[]] * 4},
    }
    name = "joint_scatter/jreg"
    for bad in (
        {"nv": plan | {"joint_scatter": False}},
        {"nv": plan | {"fixed_weight_scale": True}},
        {"incumbent": {}},
        {"checks": {"mx": []}},
    ):
        with pytest.raises(ValueError, match="joint scatter"):
            measured(name + "0", shape, 1.37, 1.66, **(metadata | bad))
    first = measured(name + "0", shape, 1.37, 1.66, **metadata)
    with pytest.raises(ValueError, match="second GPU"):
        list(coverage(first))
    second = measured(name + "1", shape, 1.34, 1.69, **metadata)
    (summary,) = coverage(first + second)
    assert not summary["pass_both"]


def test_paired_fma_uses_ordinary_rows_only():
    shape = (32, 1024, 4, 512, 128)
    plan = {"joint_scatter": True, "adjoint": "paired_fma"}
    pair = {"groups": [[]] * 4, "speedup": (2.0, 2.0, 2.0)}
    meta = {
        "nv": plan,
        "checks": {"base": [], "nv": [], "mx": []},
        "incumbent": pair,
        "stress": {"zero_rows": {"base": pair}, "zero_weights": {"base": pair}},
    }
    for bad in (
        {"stress": {}},
        {"nv": plan | {"adjoint": "paired_wide"}},
        {"incumbent": {}},
    ):
        with pytest.raises(ValueError, match="corrected paired"):
            measured("paired_fma/adj0", shape, 1.4, 1.4, **(meta | bad))
    first = measured("paired_fma/adj0", shape, 1.4, 1.23, **meta)
    with pytest.raises(ValueError, match="second GPU"):
        list(coverage(first))
    second = measured("paired_fma/adj1", shape, 1.4, 1.4, **meta)
    (row,) = coverage(first + second)
    assert row["backward"] == 1.23 and not row["pass_both"]


def test_last_use_keeps_fp32_boundary_and_same_controls():
    shape = (32, 1024, 4, 512, 128)
    plan = {"joint_scatter": True, "scatter_dy": True, "adjoint": "paired_stream"}
    meta = {
        "nv": plan,
        "control_adjoint": "paired_fma",
        "reverse": False,
        "boundary": "fp32",
        "checks": {"base": [], "nv": [], "mx": []},
        "incumbent": {"groups": [[]] * 4},
    }
    for bad in (
        {"boundary": "bf16"},
        {"reverse": True},
        {"control_adjoint": "paired_wide"},
        {"nv": plan | {"scatter_dy": False}},
        {"nv": plan | {"fixed_weight_scale": True}},
    ):
        with pytest.raises(ValueError, match="FP32 last-use"):
            measured("last_use/streamreg0", shape, 1.4, 1.4, **(meta | bad))
    first = measured("last_use/streamreg0", shape, 1.4, 1.4, **meta)
    with pytest.raises(ValueError, match="second GPU"):
        list(coverage(first))
    second = measured(
        "last_use/streamreg1", shape, 1.4, 1.30, **(meta | {"reverse": True})
    )
    (row,) = coverage(first + second)
    assert not row["pass_both"]


def test_direct_projection_needs_both_cards_and_equal_trials():
    trials = {
        f"{arm}{i}": {"ms": [[1, 1, 2 + i]] * 2, "config": {"prepack": False}}
        for arm in ("mx", "nv", "base")
        for i in range(4)
    }
    kw = {
        "trials": trials,
        "selected": {a: a + "0" for a in ("mx", "nv", "base")},
        "checks": 3,
        "replays_per_sample": 12,
        "incumbent": {"groups": [[]] * 4},
        "nv": {"prepack": False},
    }
    label = "projection_direct/dir"
    shape = (4096, 512, 1536)
    rows = measured(label + "0", shape, 1.5, 1.25, reverse=False, **kw)
    with pytest.raises(ValueError, match="second GPU"):
        list(coverage(rows))
    second = measured(label + "1", shape, 1.5, 1.19, reverse=True, **kw)
    assert not next(iter(coverage(rows + second)))["pass_both"]
    fork = "projection_direct/fork0"
    with pytest.raises(ValueError, match="dw_first"):
        measured(fork, shape, 1.5, 1.25, reverse=False, **kw)
    kw["baseline"] = "serial_direct"
    kw["nv"]["parallel"] = "dw_first"
    for i in range(4):
        trials[f"nv{i}"]["config"]["parallel"] = "dw_first"
    assert measured(fork, shape, 1.5, 1.25, reverse=False, **kw)
    trials["base1"]["config"]["dw"] = "wrong"
    with pytest.raises(ValueError, match="matching schedules"):
        measured(fork, shape, 1.5, 1.25, reverse=False, **kw)
    kw["selected"]["mx"] = "mx1"
    with pytest.raises(ValueError, match="joint time"):
        measured(label + "0", shape, 1.5, 1.25, reverse=False, **kw)
