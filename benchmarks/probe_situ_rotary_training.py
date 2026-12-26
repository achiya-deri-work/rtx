"""Replay measured QKV packing candidates on captured E128 training gradients."""

import argparse
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import compare_situ_h128_scale as scale
from . import d512_rotary as rotary
from .compare_situ_published_model import Arm, make_ids, settings


def screen(captures):
    plans = [(t, z) for z in (False, True) for t in (1, 2, 4)]
    data = [torch.empty_like(a) for a in captures[0]]
    graphs, outputs = [], []
    for tiles, zero in plans:
        rotary.transform(*data, rows=8, tiles=tiles, zero_safe=zero)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs.append(rotary.transform(*data, rows=8, tiles=tiles, zero_safe=zero))
        graphs.append(graph)
    result = []
    for layer in captures:
        for a, b in zip(data, layer, strict=True):
            a.copy_(b)
        for i, graph in enumerate(graphs):
            graph.replay()
            for j, (x, y) in enumerate(zip(outputs[0], outputs[i], strict=True)):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), (i, j)
        samples = [[] for _ in graphs]
        for k in range(14):
            order = range(len(graphs))
            for i in order if k % 2 == 0 else reversed(order):
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(24):
                    graphs[i].replay()
                b.record()
                b.synchronize()
                if k >= 2:
                    samples[i].append(a.elapsed_time(b) * 1000 / 24)
        zeros = [(g == 0).float().mean().item() for g in data[-3:]]
        print("zeros", zeros, "us", [round(median(row), 2) for row in samples])
        result.append({"zeros": zeros, "us": samples})
    return {"plans": plans, "layers": result}


def probe(src):
    record = scale.load(src)
    assert record["experts"] == 128 and record["depth"] == 4 and record["wide_repair"]
    assert str(torch.cuda.get_device_properties(0).uuid) == record["device"]
    a = argparse.Namespace(
        tokens=record["tokens"],
        depth=4,
        tall=record["tall"],
        half_panel=record.get("half_panel", False),
    )
    scale.configure(a, record)
    ids = make_ids(a, scale.CORPUS, False)
    inputs = []
    original = rotary.transform

    def save(*args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            inputs.append(tuple(t.clone() for t in args))
        return original(*args, **kwargs)

    with patch.object(rotary, "transform", save), scale.wide_repair_plans():
        arm = Arm(a, "publish", ids)
        assert len(inputs) == 4, len(inputs)
        arm.advance(256)
    assert arm.history == record["history"]["publish"][:268]
    return dict(
        device=record["device"],
        tokens=a.tokens,
        step=len(arm.history),
        **screen(inputs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        record = probe(args.src)
    with args.out.open("x") as f:
        json.dump(record, f, allow_nan=False)
