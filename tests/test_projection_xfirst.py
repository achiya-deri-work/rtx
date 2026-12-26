"""Check D512 fresh and supplied weight projection schedules."""

import json

import pytest

from benchmarks import probe_projection_xfirst as probe
from benchmarks.compare_projection_weight_supply import X_PLAN


def test_warp_ownership():
    specs = list(probe.plans())
    assert specs[0] == probe.BASE and len(specs) == len(set(specs)) == 29
    for warps, jobs, mode in [*specs[1:], X_PLAN]:
        assert jobs % warps == 0
        x = list(range(jobs))
        w = []
        for u in range(jobs):
            if mode == 1:
                if u < 8192 - jobs:
                    x.append(u + jobs)
                if 8192 - jobs <= u < 9216 - jobs:
                    w.append(u + jobs - 8192)
            elif mode == 2:
                if u < 1024:
                    w.append(u)
                elif u < 9216 - jobs:
                    x.append(u + jobs - 1024)
            elif mode == 3:
                group = u // 4
                if group % 4 == 0 and u < 4096:
                    w.append((group // 4) * 4 + u % 4)
                elif u < 9216 - jobs:
                    j = u - ((group + 3) // 4) * 4
                    if j < 8192 - jobs:
                        x.append(j + jobs)
            else:
                assert mode == 4
                if u < 8192 - jobs:
                    x.append(u + jobs)
        assert sorted(x) == list(range(8192))
        assert sorted(w) == ([] if mode == 4 else list(range(1024)))


def test_archive(tmp_path):
    from benchmarks.report_projection_xfirst import ROOT, rebuild

    rebuild(ROOT, tmp_path)
    for name in ("paired.csv", "screens.csv", "supply.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.parametrize("wrong", ["ready", "fresh", "refresh", "nv_saved"])
def test_reject_unmatched_supply(wrong):
    from benchmarks.report_projection_xfirst import ROOT, supply_rows

    data = json.loads((ROOT / "supply0.json").read_bytes())
    data["comparisons"][wrong][0] = "mx_refresh" if wrong != "refresh" else "mx_ready"
    with pytest.raises(AssertionError):
        list(supply_rows(0, data))


def test_reject_unmeasured_choice():
    from benchmarks.report_projection_xfirst import ROOT, supply_rows

    data = json.loads((ROOT / "tuned0.json").read_bytes())
    data["winner"]["1"]["mx"] = (data["winner"]["1"]["mx"] + 1) % 12
    with pytest.raises(AssertionError):
        list(supply_rows(0, data))
