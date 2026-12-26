"""Trace compiled H128 fresh-weight training winners and their full MXFP8 controls."""

import json
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule

from .compare_situ_gate_pack import plans, study


def trace():
    folder = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/gate"
    data = json.loads((folder / "search1.json").read_text())
    live = {}
    for row in data["rows"]:
        idx = row["index"]
        if idx not in (3, 6, 0):
            continue
        shape, _, _ = plans(idx)
        assert tuple(row["shape"]) == tuple(shape)
        work = study.job.pair.inputs(shape)
        ref = study.job.pair.oracle(*work)
        for label, plan in (
            ("nv", SiTUExpertSchedule(**row["selected"])),
            ("mx", study.case(idx)[2]),
        ):
            graph = study.capture(label, "base", plan, work)
            torch.manual_seed(314)
            study.job.pair.screen(graph, ref)
            live[f"{idx}_{label}"] = graph, work
        del ref
    for _ in range(40):
        for (f, b, *_), _work in live.values():
            f.replay()
            b.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for key, ((f, b, *_), _work) in live.items():
        with torch.cuda.nvtx.range("gate_pack_" + key):
            for _ in range(24):
                f.replay()
                b.replay()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        trace()
