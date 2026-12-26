"""Recheck full H128 layer graphs against the registered E64 and E128 plans."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule

from .compare_situ_mx import capture, inputs, oracle, screen
from .compare_situ_step import dynamic
from .probe_situ_bank_table import whichtest


def registered(idx):
    shape, _, mx = whichtest(idx)
    study = {3: "retention/evreg0", 6: "last_use/streamreg0"}[idx]
    rows = json.loads(Path(f"docs/nvfp4_goal/{study}.json").read_text())
    row = next(r for r in rows if r["shape"] == list(shape))
    if row["mx"] != json.loads(json.dumps(mx.to_dict())):
        raise ValueError("MXFP8 plan changed")
    return shape, SiTUExpertSchedule(**row["nv"]), mx


def layer_graph(plan, data, *, mx=False):
    args, ids, inv, dy = data

    def fn(x, gu, down, v):
        return dynamic("mx" if mx else "nv", plan, x, gu, down, (ids, v, inv))

    torch.compiler.reset()
    torch.manual_seed(321)
    return capture(fn, args, dy)


def collect(idx):
    shape, nv, mx = registered(idx)
    data = inputs(shape)
    ref = oracle(*data)
    plans = {"mx": mx, "nv": nv}
    if idx == 3:
        plans["joint"] = replace(
            nv, joint_scatter=True, adjoint="paired_stream", gate="fma", wide_down=True
        )
    graphs = {}
    report = {"shape": shape, "mx": mx.to_dict()}
    for key, plan in plans.items():
        if key != "mx":
            report[key] = asdict(plan)
        graphs[key] = layer_graph(plan, data, mx=key == "mx")
        torch.manual_seed(321)
        report[key + "_screen"] = screen(graphs[key], ref)
        if key not in ("mx", "nv"):
            torch.testing.assert_close(
                graphs[key][2:], graphs["nv"][2:], rtol=0, atol=0
            )
        print(idx, key, report[key + "_screen"][0], flush=True)
    return graphs, data, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("indices", type=int, nargs="+", choices=[3, 6])
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        live = {i: collect(i) for i in a.indices}
        with a.out.open("x") as f:
            json.dump({i: v[2] for i, v in live.items()}, f, indent=2)
            f.write("\n")
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for i, (graphs, _, _) in live.items():
            for _ in range(12):
                for name, (f, b, *_) in graphs.items():
                    for phase, g in (("f", f), ("b", b)):
                        with torch.cuda.nvtx.range(f"situ_{i}_{name}_{phase}"):
                            g.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
