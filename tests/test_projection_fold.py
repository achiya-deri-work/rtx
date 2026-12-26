"""D512 packer assignment and recorded replay comparisons."""

import json

import pytest

from benchmarks import probe_projection_fold as fold
from benchmarks import probe_projection_preset as preset
from benchmarks.report_projection_fold import ROOT, rebuild
from benchmarks.report_projection_turns import screen_rows


@pytest.mark.parametrize("study,count", [(fold, 28), (preset, 20)])
def test_ownership(study, count):
    configs = list(study.plans())
    assert len(set(configs)) == len(configs) == count
    assert configs[0] == study.BASE
    for warps, jobs, mode in configs[1:]:
        assert jobs % warps == 0
        assert mode in {1, 2, 3}
        assert 4608 <= jobs <= 9216
        assert study.pack((warps, jobs, mode)).jobs == jobs
        work = []
        for warp in range(jobs):
            if mode == 3:
                if warp < 1024:
                    work.append(warp)
                start = warp - 1024 + (jobs if warp < 1024 else 0)
                work.extend(1024 + j for j in range(start, 8192, jobs))
            elif mode == 2:
                work.append(warp)
                if warp < 9216 - jobs:
                    work.append(warp + jobs)
            else:
                work.extend(range(warp, 9216, jobs))
        assert sorted(work) == list(range(9216))


def test_tables(tmp_path):
    rebuild(ROOT, tmp_path)
    for name in ("screens.csv", "paired.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.parametrize("label", ["fold", "preset"])
def test_reject_mismatched_search(label):
    pair = json.loads((ROOT / f"{label}pair0.json").read_bytes())
    pair["choice"]["8"] = [0]
    with pytest.raises(AssertionError):
        list(screen_rows(ROOT / f"{label}0.json", pair, label, 0))
