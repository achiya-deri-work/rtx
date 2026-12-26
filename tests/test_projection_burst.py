"""D512 panel ownership, scale placement, and held-out replay audits."""

import json

import pytest
import torch

from benchmarks import probe_projection_burst as burst
from benchmarks.report_projection_burst import ROOT, rebuild
from benchmarks.report_projection_turns import screen_rows


def test_scale_order():
    # Exercise both tie directions and their immediate FP32 neighbors
    # in every binade from the smallest product quantum to the sum bound.
    boundaries = ((torch.arange(128) + 128.5) / 128).view(-1, 1)
    mid = torch.ldexp(boundaries.expand(-1, 53), torch.arange(-20, 33)).flatten()
    below = torch.nextafter(mid, torch.zeros_like(mid))
    above = torch.nextafter(mid, mid * 2)
    vals = torch.cat([torch.zeros(1), below, mid, above])
    vals = torch.cat([vals, -vals])
    before = (vals * 2**-17).bfloat16()
    after = vals.bfloat16() * 2**-17
    assert torch.equal(before.view(torch.int16), after.view(torch.int16))


def test_exchanges():
    plans = list(burst.plans())
    assert plans[0] == burst.BASE and len(plans) == len(set(plans)) == 32
    assert {(1, *p[1:]) for p in plans} == {p for p in plans if p[0]}
    for _, count, width, _ in plans:
        if width == 2:
            continue
        covered = []
        for start in range(0, 8, count):
            for k in range(count):
                if width == 32 and k % 2:
                    continue
                for lane in range(16 if width == 16 else 32):
                    panel = start + k + (lane // 16 if width == 32 else 0)
                    assert start <= panel < start + count
                    row = lane % 16
                    halves = [lane // 16] if width == 8 else [0, 1]
                    for h in halves:
                        covered.append(panel * 32 + (row ^ (4 * h)) + 16 * h)
        assert sorted(covered) == list(range(256))


def test_tables(tmp_path):
    rebuild(ROOT, tmp_path)
    for name in ("screens.csv", "paired.csv", "scale.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


def test_reject_mismatched_search():
    pair = json.loads((ROOT / "pair0.json").read_bytes())
    pair["choice"]["1"] = [0]
    with pytest.raises(AssertionError):
        list(screen_rows(ROOT / "screen0.json", pair, "burst", 0))


def test_rankings(tmp_path):
    from benchmarks.report_projection_rank_replay import rebuild as replay

    replay(out=tmp_path)
    assert (tmp_path / "ranking.csv").read_bytes() == (
        ROOT / "ranking.csv"
    ).read_bytes()


def test_shared_choice():
    from benchmarks.compare_projection_burst import choose

    data = {
        "1_1": {"fast": [[1, 50]], "base": [[3, 3]], "both": [[2, 2]]},
        "8_1": {"fast": [[5, 1]], "base": [[3, 3]], "both": [[3, 2]]},
    }
    assert choose(data, "base") == "both"
    data["1_1"]["both"] = [[3, 1]]
    assert choose(data, "base") == "base"
