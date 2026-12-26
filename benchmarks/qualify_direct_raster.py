"""Equal-trial direct QKV and O projection training, without prenorm."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import median

import torch

from rtx.autotune.measurement import capture_graph, measure_graph_batches
from rtx.autotune.preparation_runtime import _warm_measurement_graph
from rtx.experimental_direct_projection import direct_projection
from rtx.fp8 import mxfp8_linear

from . import qualify_eden_training as modules
from .compare_eden_pack import validate
from .compare_situ_mx import capture, measure, screen, speed
from .tail_thorough import mx_linear


def mx_plans():
    base = {"idx": 1, "f": "n2", "dx": "n2", "dw": "n2", "stream": "dual_stream"}
    return [
        base | change
        for change in (
            {},
            {"stream": "single"},
            {"idx": 0},
            {"idx": 2},
            {"f": "m2"},
            {"f": "n4"},
            {"dx": "m2"},
            {"dw": "m2"},
        )
    ]


def mx_op(plan, m, n, d):
    f, b = mx_linear(plan, m, n, d)

    def project(x, w):
        return mxfp8_linear(x, w, autotune=False, dynamic_config=f, backward_config=b)

    return project


def mx_trials(x, w, *, plans=None):
    n, d = w.shape
    m = x.numel() // d
    args = (x.view(m, d).detach().requires_grad_(), w)
    rows = []
    with torch.random.fork_rng(devices=[x.device]):
        torch.cuda.manual_seed(711)
        dy = torch.randn(m, n, device=x.device, dtype=x.dtype)
        for plan in mx_plans() if plans is None else plans:
            op = mx_op(plan, m, n, d)

            def run(op=op):
                y = op(*args)
                return y.detach(), *torch.autograd.grad(y, args, dy)

            actual = run()
            if not rows:
                reference = actual
            for a, b in zip(actual, reference, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with capture_graph(graph, torch.cuda.current_stream()):
                outputs = run()
            _warm_measurement_graph(graph)
            times, _ = measure_graph_batches(
                graph, samples=7, calls_per_sample=4, device=x.device
            )
            for a, b in zip(outputs, reference, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            rows.append({"config": plan, "ms": times})
    return rows


def run(root, m, n, replay, reverse, defer=False):
    modules.CASES["direct"] = ("direct", m, 512, n)
    x, (base, tuned), dy = modules.setup("direct")
    w = base.weight
    state = torch.cuda.get_rng_state()
    path = root / f"{m}-{n}"
    if not replay:
        path.mkdir(parents=True)
    cache = path / "cache"
    tuned.autotune_(x, effort="quick", output_dir=cache)
    result = tuned.tuning_result(x)
    nv = asdict(result.config)
    print(m, n, result.evaluated_trials, nv, flush=True)
    if not torch.equal(state, torch.cuda.get_rng_state()):
        raise ValueError("Tuning advanced the training RNG")
    if not replay:
        rows = []
        for line in (cache / "observations.jsonl").read_text().splitlines():
            obs = json.loads(line)
            if obs["outcome"]["status"] != "ok" or obs["kernel_revision"] != 3:
                raise ValueError(obs)
            rows.append({"config": obs["config"], "ms": obs["outcome"]["timings_ms"]})
        mx = mx_trials(x, w)
        if result.evaluated_trials != len(rows) or len(rows) != len(mx):
            raise ValueError("Trial count mismatch")
        best = min(mx, key=lambda row: median(row["ms"]))["config"]
        record = {
            "m": m,
            "n": n,
            "d": 512,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "context": result.context_id,
            "nv": nv,
            "mx": best,
            "trials": {"mx": mx, "nv": rows},
        }
        (path / "search.json").write_text(json.dumps(record, indent=2) + "\n")
        return
    doc = json.loads((path / "search.json").read_text())
    if (
        result.evaluated_trials
        or doc["nv"] != nv
        or doc["context"] != result.context_id
    ):
        raise ValueError("Fresh-process selection differs")
    if defer:
        if not nv["prepack"]:
            print("Already deferred", m, n, flush=True)
            return
        doc["original_nv"] = nv
        doc["nv"] = nv | {"prepack": False}
    torch.compiler.reset()
    control = modules.capture_module(base, x, dy)
    graphs = {}
    labels = ("nv", "mx") if reverse else ("mx", "nv")
    for label in labels:
        torch.compiler.reset()
        if label == "mx":
            graphs[label] = capture(mx_op(doc["mx"], m, n, 512), (x, w), dy)
        elif defer:
            graphs[label] = capture(partial(direct_projection, **doc["nv"]), (x, w), dy)
        else:
            graphs[label] = modules.capture_module(tuned, x, dy)
    validate(control, graphs["nv"], x, w, dy)
    with torch.no_grad():
        torch.manual_seed(812)
        x.normal_()
        w.normal_(std=0.02)
        dy.normal_(std=0.01)
        a = x.flatten(0, 1).float()
        b = w.float()
        g = dy.flatten(0, 1).float()
        refs = (a @ b.T, g @ b, g.T @ a)
        errors = {key: screen(graphs[key], refs)[1] for key in labels}
    measured = measure(graphs, labels, 12)
    ratios, gain = speed(measured["groups"])
    doc.update(
        measured,
        ratios=ratios,
        speedup=gain,
        errors=errors,
        cache_trials=result.evaluated_trials,
        reverse=reverse,
    )
    print(m, n, gain, flush=True)
    with (path / ("deferred.json" if defer else "replay.json")).open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--tokens", type=int, nargs="+", default=[32768, 8192, 16384])
    p.add_argument("--widths", type=int, nargs="+", default=[1536, 512])
    p.add_argument("--replay", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--defer", action="store_true", help="Replay with only column packing deferred"
    )
    args = p.parse_args()
    if args.defer and not args.replay:
        p.error("--defer requires --replay")
    with torch.cuda.stream(torch.cuda.Stream()):
        for m in args.tokens:
            for n in args.widths:
                run(args.root, m, n, args.replay, args.reverse, args.defer)
