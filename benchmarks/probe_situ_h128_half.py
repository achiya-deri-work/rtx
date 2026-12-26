"""Screen half-panel expert projections together with the final route reduction."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_panel import _prepare

from .probe_situ_h128_movement import capture, inputs, settings
from .tune_tail_thorough import timed


def project(data, wide, vector, lanes, tile):
    a, b, _, _, _, ids, _, inverse = data
    e, c = ids.shape
    y = a.new_empty(
        (inverse.shape[0], b.shape[0] // e),
        dtype=torch.float32 if a.shape[1] == 64 else torch.bfloat16,
    )
    scratch = a.new_empty((e * c, 64), dtype=torch.bfloat16)
    run = _prepare(data, scratch, y, wide, vector, lanes, tile)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    graph.replay()
    return graph, y, scratch


def run(shape, combine):
    data = inputs(shape, combine)
    base = capture(data, combine, 128, False, 4, 32, 128)
    graphs = [base]
    rows = [{"plan": "original", "us": []}]
    for tile in [128] if combine else [128, 256]:
        for wide in [True, False]:
            for vector, lanes in [(4, 16), (8, 8), (4, 8)]:
                plan = wide, vector, lanes, tile
                print("trying", combine, plan, flush=True)
                graph, y, scratch = project(data, *plan)
                torch.testing.assert_close(y, base[1], atol=0, rtol=0)
                graphs.append((graph, (y, scratch)))
                rows.append({"plan": plan, "us": []})
    for i in range(10):
        for idx, ms in timed(graphs, list(range(len(rows)))[:: 1 - 2 * (i % 2)], 12):
            if i >= 2:
                rows[idx]["us"].append(1000 * ms)
    for row in rows:
        row["median"] = median(row["us"])
        print(combine, row["plan"], round(row["median"], 2))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokens", type=int, choices=(32768, 65536), default=65536)
    args = parser.parse_args()
    settings()
    shape = [128, args.tokens // 32, 4, 768, 128]
    torch.manual_seed(711)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        result = {name: run(shape, name == "combine") for name in ("combine", "dx")}
    with args.out.open("x") as f:
        json.dump(
            dict(
                result,
                device=str(torch.cuda.get_device_properties(0).uuid),
                shape=shape,
            ),
            f,
            allow_nan=False,
        )
