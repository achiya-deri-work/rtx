"""Measure D512 down dW alternatives in compiled, replayed SiTU."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from . import compare_situ_mx as bench
from . import masked_down_source as experiment
from .compare_situ_backward import ORDERS, capture

src = experiment.src
shape = (8192, 512, 1280)
names = (*src.MODES, "wx", "mx")


def score(rows):
    out = {}
    for name in names[1:]:
        assert tuple("".join(r[0] for r in group) for group in rows[name]) == ORDERS
        out[name] = {}
        for col, field in enumerate(("forward", "backward", "both"), 1):
            groups = [
                [median(r[col] for r in group if r[0] == key) for key in "AB"]
                for group in rows[name]
            ]
            assert all(0 < x < 5000 for pair in groups for x in pair)
            out[name][field] = {
                "control_us": median(x for x, _ in groups),
                "variant_us": median(y for _, y in groups),
                "speed": median(x / y for x, y in groups),
                "groups": [x / y for x, y in groups],
            }
    return out


def measure(graph):
    f, b, _, _ = graph
    f.replay()
    b.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    events[0].record()
    for _ in range(32):
        f.replay()
    events[1].record()
    for _ in range(32):
        b.replay()
    events[2].record()
    events[-1].synchronize()
    return [
        events[i].elapsed_time(events[j]) * 1000 / 32
        for i, j in ((0, 1), (1, 2), (0, 2))
    ]


def check(graphs, args, dy):
    checks = []
    for seed in (741, 742, 743):
        with torch.no_grad():
            torch.cuda.manual_seed(seed)
            args[0].normal_()
            dy.normal_(std=0.01)
        for f, b, y, g in graphs.values():
            torch.cuda.manual_seed(seed + 10)
            f.replay()
            b.replay()
            assert all(v.isfinite().all() for v in (y, *g))
        ref = graphs["nn"]
        for key in names[:-1]:
            assert torch.equal(ref[2], graphs[key][2])
        for key in ("scale", "z", "both", "full"):
            baseline = graphs["wx"] if key == "full" else ref
            for i in (0, 1):
                assert torch.equal(baseline[3][i], graphs[key][3][i])
            assert not torch.equal(baseline[3][2], graphs[key][3][2])
        assert torch.equal(graphs["both"][3][2], graphs["full"][3][2])
        # Each graph starts its comparison at the same seed. Check RNG progress
        # inside an uninterrupted pair of forward/backward calls per variant.
        for key in names[:-1]:
            f, b, _, g = graphs[key]
            torch.cuda.manual_seed(seed + 10)
            prior = g[2].clone()
            f.replay()
            b.replay()
            assert torch.equal(prior, g[2])
            f.replay()
            b.replay()
            assert not torch.equal(prior, g[2])
        checks.append([seed, float(ref[2].detach().float().norm())])
    assert len({n for _, n in checks}) == len(checks)
    return checks


def run(reverse):
    raw = (experiment.trace.phase.ROOT / "d512" / "plans.json").read_bytes()
    config = json.loads(raw)["situ"]
    plan = src.eden.SiTUSchedule(**config["nv"])
    args, _, _, dy = bench.inputs(shape)
    order = list(reversed(names)) if reverse else list(names)
    graphs = {}
    for name in order:

        def layer(x, g, w, key=name):
            if key == "mx":
                return bench.saved_situ(x, g, w, **config["mx"])
            return src.situ(x, g, w, plan, key)

        graphs[name] = capture(layer, args, dy)
        print("captured", name, flush=True)
    checks = check(graphs, args, dy)
    rows = {key: [] for key in order if key != "nn"}
    for i, seq in enumerate(ORDERS):
        if i:
            time.sleep(4)
        for key in rows if i % 2 == 0 else reversed(rows):
            for label in "ABBA":
                measure(graphs["nn" if label == "A" else key])
            group = []
            for label in seq:
                group.append([label, *measure(graphs["nn" if label == "A" else key])])
            rows[key].append(group)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "shape": shape,
        "source": {
            **experiment.hashes(),
            Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "plan": sha256(raw).hexdigest(),
        "checks": checks,
        "rows": rows,
        "times": score(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    experiment.train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
        src.study(),
    ):
        result = run(args.reverse)
    with args.path.open("x") as f:
        json.dump(result, f, allow_nan=False)
    for key, row in result["times"].items():
        print(key, row["backward"], flush=True)
