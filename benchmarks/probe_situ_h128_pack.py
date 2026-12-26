"""Screen row slabs for fixed 4/6 packing followed by NVFP4 projection."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_direct_projection import _pack_pair, _prepared

from .report_situ_h128_scale import CONTROL, load
from .tune_situ_h128_front import inputs, settings
from .tune_tail_thorough import timed


def run(record, role):
    n = record["tokens"]
    (x, w), _ = inputs(n, record["bank"][3], role, 8113)
    chosen = record["selected"][role + "nv"][0]

    def op(rows, tile):
        out = x.new_empty((n, w.shape[0]))
        for start in range(0, n, rows):
            part = x.narrow(0, start, rows)
            qx, ax, qw, aw, f = _pack_pair(
                part, w, x.new_empty(0, dtype=torch.float32), True
            )
            _prepared(qx, qw, ax, aw, f, tile, out.narrow(0, start, rows))()
        return out

    graphs = []
    rows = []
    for m in (n, n // 2, n // 4, n // 8):
        for tile in dict.fromkeys(
            (chosen, "k256_full_n", "projection_wide", "k256", "plain")
        ):
            op(m, tile)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = op(m, tile)
            graph.replay()
            if not graphs:
                ref = out.clone()
                assert ref.isfinite().all() and ref.any()
            exact = torch.equal(ref, out)
            rows.append({"rows": m, "tile": tile, "exact": exact, "ms": []})
            graphs.append((graph, out))
    for i in range(12):
        for idx, ms in timed(graphs, list(range(len(rows)))[:: 1 - 2 * (i % 2)], 16):
            if i >= 2:
                rows[idx]["ms"].append(ms)
    for row in rows:
        print(
            role,
            row["rows"],
            row["tile"],
            row["exact"],
            round(median(row["ms"]) * 1000, 2),
            flush=True,
        )
    x[0::5].zero_()
    w[::10].mul_(2)
    for (graph, out), row in zip(graphs, rows, strict=True):
        graph.replay()
        if row["exact"] and not torch.equal(out, graphs[0][1]):
            raise ValueError("Changed dynamic output")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    settings()
    record = load(CONTROL.parents[1] / "scale/long.json")
    assert str(torch.cuda.get_device_properties(0).uuid) == record["device"]
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        data = {key: run(record, key) for key in ("out", "qkv")}
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
