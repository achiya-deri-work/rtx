"""Expanded dense Muon and complete-update tuning evidence."""

import csv
import json
import math
from statistics import median

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.report_dense_refresh import DEST, audit, summarize, write
from benchmarks.situ_dense_muon import grouped, groups, rate_table, reference
from benchmarks.tune_dense_refresh import portfolio
from rtx.autotune.projection_phases import accept_columns


def entries(d, device):
    h = d * 5 // 2
    return [
        (x.bfloat16(), x, torch.zeros_like(x), rows)
        for _ in range(2)
        for n, k, rows in ((3 * d, d, 64), (d, d, d), (2 * h, d, h), (d, h, d))
        for x in [torch.randn(n, k, device=device) * 0.01]
    ]


@pytest.mark.parametrize("width", [512, 1024])
def test_axes(width):
    items = entries(width, "meta")
    with pytest.raises(ValueError):
        groups(items, width)
    plan = groups(items, width, expanded=True)
    assert [len(parts) for _, parts in plan] == [2] * 4
    assert [rows for rows, _ in plan] == [64, width, width * 5 // 2, width]
    assert set(rate_table(plan)) == {width, width * 5 // 2}


@gpu
@pytest.mark.parametrize("width", [512, 1024])
@torch.no_grad()
def test_exact_update(width):
    torch.manual_seed(814)
    items = entries(width, "cuda")
    refs = [(p.clone(), m.clone(), buf.clone(), n) for p, m, buf, n in items]
    plan = groups(items, width, expanded=True)
    table = rate_table(plan)
    for n, rates in table.items():
        torch.testing.assert_close(
            rates,
            rates.new_tensor([1 - 3e-5, -3e-4 * 0.2 * math.sqrt(n)]),
            atol=0,
            rtol=0,
        )
    for magnitude, scale in ((0.0, 1.0), (1e-6, 1.0), (0.02, 0.139)):
        for (p, *_), (q, *_) in zip(items, refs, strict=True):
            p.grad = q.grad = torch.randn_like(p) * magnitude
        clip = table[width].new_tensor(scale)
        reference(refs, clip)
        grouped(plan, clip, table)
        for actual, expected in zip(items, refs, strict=True):
            for x, y in zip(actual[:3], expected[:3], strict=True):
                assert torch.equal(x, y)


@pytest.mark.parametrize("width", [512, 1024])
def test_schedules(width):
    records = json.loads((DEST / f"d{width}" / "plans.json").read_bytes())
    for name in ("out", "qkv", "situ"):
        plan = records[name]
        assert plan["nv_trials"] == 32 and plan["hot_trials"] == 0
        assert all(t["outcome"]["status"] == "ok" for t in plan["trials"])
        assert plan["nv"] in [t["config"] for t in plan["trials"]]
        if name == "situ":
            assert len(plan["mx_trials"]) == 3
            assert all(c > 0.85 and err < 0.6 for c, err in plan["nv_cosine_rel_l2"])
            continue
        assert [r["config"] for r in plan["mx_trials"]] == portfolio(plan["mx"])
        assert (
            min(plan["mx_trials"], key=lambda r: median(r["ms"]))["config"]
            == plan["mx"]
        )
        evidence = plan["evidence"]
        base, columns = evidence["bf16"], evidence["columns"]
        if plan["nv"]["prepack"]:
            matched = evidence["matched"]
            assert matched["plan"] == dict(
                columns["plan"], prepack=False, fwd=base["plan"]["fwd"]
            )
            assert accept_columns(
                baseline=base["joint"],
                matched=matched["joint"],
                packed=columns["joint"],
                backward=columns["backward"],
                matched_backward=matched["backward"],
                added_forward=columns["forward"] - base["forward"],
            )
        else:
            assert columns["joint"] >= base["joint"]


def test_archive(tmp_path):
    write(tmp_path / "updates.csv", summarize(DEST))
    assert (tmp_path / "updates.csv").read_bytes() == (
        DEST / "updates.csv"
    ).read_bytes()
    folder = DEST / "d512"
    run = json.loads((folder / "stackmuon.json").read_bytes())
    run["history"]["nv_batch"][523][0] += 0.1
    with pytest.raises(AssertionError):
        audit(run, (folder / "plans.json").read_bytes())


def test_trace():
    with (DEST / "profile.csv").open() as f:
        records = list(csv.DictReader(f))
    for k in ("mx", "nv"):
        rows = [r for r in records if r["arm"] == k]
        assert [int(r["step"]) for r in rows] == list(range(13, 25))
        for row in rows:
            assert sum(float(v) for v in list(row.values())[4:]) == pytest.approx(
                float(row["ms"])
            )
