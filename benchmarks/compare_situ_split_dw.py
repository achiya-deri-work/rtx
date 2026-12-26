"""Test fresh full SiTU schedules selected by the separate packed dW screen."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import SHARED_SCHEDULE

from . import compare_situ_mx as bench
from .compare_masked_updates import order

KEYS = ("mx", "base", "trial")


def measure(graphs, reverse):
    groups = []
    for i in range(4):
        if i:
            time.sleep(4)
        block = []
        for name in order(KEYS, i, reverse):
            f, b, *_ = graphs[name]
            events = [
                [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                for _ in range(12)
            ]
            for start, mid, end in events:
                start.record()
                f.replay()
                mid.record()
                b.replay()
                end.record()
            end.synchronize()
            block.append(
                [
                    name,
                    *[
                        sum(e[i].elapsed_time(e[j]) for e in events) / len(events)
                        for i, j in [(0, 1), (1, 2), (0, 2)]
                    ],
                ]
            )
        groups.append(block)
    ms = {
        key: [
            median(r[i] for group in groups for r in group if r[0] == key)
            for i in (1, 2, 3)
        ]
        for key in KEYS
    }
    ratios = {}
    for ref in ("mx", "base"):
        pair = [
            [
                ("mx" if name == ref else "nv", *times)
                for name, *times in g
                if name in (ref, "trial")
            ]
            for g in groups
        ]
        ratios[ref] = bench.speed(pair)
    return {"groups": groups, "ms": ms, "ratios": ratios}


def compare(src, tokens):
    torch.compiler.reset()
    d = src["width"]
    reverse = d == 768
    screen = json.loads(Path("docs/nvfp4_goal/masked_e32/jointdw1.json").read_text())[
        "plans"
    ]
    base = {**asdict(SHARED_SCHEDULE), **screen["nv"]}
    trials = [r for r in src["rows"] if r["shape"][-1] == tokens]
    assert [r["shape"] for r in trials] == [[d, 512, tokens], [1024, d, tokens]]

    def tile(r):
        name = r["winner"]
        return name if name != "plain" else ""

    trial = dict(base, down_dw_tile=tile(trials[0]), gu_dw_tile=tile(trials[1]))
    args, _, _, dy = bench.inputs((tokens, d, 512))
    reference = bench.oracle(args, None, None, dy)
    graphs, quality, memory = {}, {}, {}
    for key in KEYS[::-1] if reverse else KEYS:
        fn, _ = bench.candidate(
            "dense",
            "mx" if key == "mx" else "nv",
            trial if key == "trial" else base,
            0,
            None,
            None,
            rotation_size=16,
        )
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graphs[key] = bench.capture(fn, args, dy)
        memory[key] = torch.cuda.max_memory_allocated() - before
        torch.cuda.manual_seed(991)
        quality[key] = bench.screen(graphs[key], reference)[1]
    diffs = []
    for seed in (811, 812, 813):
        values = []
        torch.manual_seed(seed)
        with torch.no_grad():
            args[0].normal_()
            dy.normal_(std=0.01)
            if seed == 812:
                args[0][::7] = 0
                dy[::3] = 0
        for name in ("base", "trial"):
            torch.cuda.manual_seed(seed)
            f, b, y, grads = graphs[name]
            f.replay()
            b.replay()
            values.append((y, *grads, torch.cuda.get_rng_state()))
        for i in (0, 1, 4):
            assert torch.equal(values[0][i], values[1][i]), i
        errors = [
            float(
                (x.detach().float() - y.detach().float()).norm()
                / x.detach().float().norm()
            )
            for x, y in zip(*values, strict=True)
        ]
        assert all(v < 0.005 for v in errors)
        diffs.append(errors)
    result = measure(graphs, reverse)
    print(
        tokens,
        trial["down_dw_tile"],
        trial["gu_dw_tile"],
        {k: v[1] for k, v in result["ratios"].items()},
        flush=True,
    )
    return {
        "tokens": tokens,
        "plan": trial,
        "base": base,
        "errors": diffs,
        "peak": memory,
        "oracle": quality,
        **result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assert not a.output.exists()
    src = json.loads(a.screen.read_text())
    assert src["device"] == str(torch.cuda.get_device_properties(0).uuid) and src[
        "torch"
    ] == str(torch.__version__)
    data = dict(src, rows=[])
    with torch.cuda.stream(torch.cuda.Stream()):
        for tokens in (32768, 8192, 16384):
            data["rows"].append(compare(src, tokens))
            a.output.write_text(json.dumps(data, allow_nan=False) + "\n")
