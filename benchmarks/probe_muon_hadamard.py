"""Replay the same real D512 projection operands for accuracy and localized cost."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from . import muon_forward_correction as correction
from . import muon_selective_correction as select
from . import probe_projection_updates as snap
from . import train_muon_hadamard as train
from .compare_situ_backward import ORDERS
from .profile_eden_factorial import summary
from .tune_eden_projection import plan

MODES = ("base", "mx", *train.MODES, "both", "vo")
REPS = 24


def inputs(root, seed):
    args, ids = snap.saved.parameters(root, "mx", snap.saved.TOKENS)
    model, forward, meta = snap.model_for(args, seed, ids)
    state = snap.restore(root, "base", seed, 2800, model, meta)
    checked = snap.check_restored(root, state, model, forward, ids)
    model.eval()
    samples = []

    def hook(layer, inputs):
        samples.append((inputs[0].reshape(-1, 512).contiguous(), layer.weight.detach()))

    handles = []
    for mod in model.modules():
        if isinstance(mod, snap.Crossover):
            mod.mode = "fixed"
            handles.append(mod.register_forward_pre_hook(hook))
    forward(ids[snap.study.STEPS])
    for h in handles:
        h.remove()
    if len(samples) != 12 or [w.shape[0] for _, w in samples] != [1536, 512] * 6:
        raise ValueError("Wrong projection order")
    return samples, {
        "loss_check": checked,
        "master_hash": state["master_hash"],
        "samples_hash": snap.digest([t for pair in samples for t in pair]),
    }


def functions(mode):
    from rtx.fp8 import MXFP8Problem

    mx = {n: plan("mx", 1, MXFP8Problem(4096, n, 512))[0] for n in (512, 1536)}

    def operation(x, w, signs, key):
        if mode == "base":
            return snap.study.probe.projection(x, w, mode="base", reserve=False)
        if mode == "mx":
            return mx[w.shape[0]](x, w)
        if mode == "both":
            return correction.projection(x, w, mode)
        if mode == "vo":
            return select.projection(x, w, mode)
        return train.pack.projection(x, w, signs, key, *train.MODES[mode])

    return torch.compile(
        operation, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )


def capture(samples, signs, keys, mode):
    torch.compiler.reset()
    fn = functions(mode)

    def call():
        return [fn(x, w, signs[i], keys[i]) for i, (x, w) in enumerate(samples)]

    for _ in range(3):
        warm = call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = call()
    graph.replay()
    scores = []
    for i, ((x, w), y, initial) in enumerate(zip(samples, out, warm, strict=True)):
        if not torch.equal(y, initial) or not y.isfinite().all():
            raise ValueError("Capture mismatch")
        expected = x.float() @ w.float().T
        for role, ref, pred in zip(
            "qkv" if i % 2 == 0 else "o",
            expected.split(512, -1),
            y.float().split(512, -1),
            strict=True,
        ):
            error = pred - ref
            scores.append(
                {
                    "layer": i // 2,
                    "role": role,
                    "error2": error.square().sum().item(),
                    "signal2": ref.square().sum().item(),
                    "dot_error": (ref * error).sum().item(),
                }
            )
    return graph, out, scores


def measure(graph):
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(REPS):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / REPS


@torch.no_grad()
def run(root, output, seed):
    if output.exists():
        raise FileExistsError(output)
    samples, meta = inputs(root, seed)
    signs, keys, signature = train.schedule(seed)
    signs, keys = signs.cuda(), keys[0].cuda()
    cases = {}
    reverse = seed == 712
    for mode in reversed(MODES) if reverse else MODES:
        cases[mode] = capture(samples, signs, keys, mode)
        print("captured", mode, flush=True)
    for _ in range(4):
        for graph, _, _ in cases.values():
            measure(graph)
    # One stock vs each challenger pair per slot. Alternate pair order too.
    rows = []
    for group, order in enumerate(ORDERS):
        if group:
            time.sleep(4)
        for slot, label in enumerate(order):
            modes = list(MODES[1:])
            if (slot + group) % 2:
                modes.reverse()
            for mode in modes:
                name = mode if (label == "B") ^ reverse else "base"
                rows.append(
                    {
                        "group": group,
                        "slot": slot,
                        "pair": mode,
                        "mode": name,
                        "us": measure(cases[name][0]),
                    }
                )
    stats = {}
    for mode in MODES[1:]:

        def values(name, group=None, pair=mode):
            return [
                r["us"]
                for r in rows
                if r["pair"] == pair
                and r["mode"] == name
                and (group is None or r["group"] == group)
            ]

        ratios = [median(values(mode, i)) / median(values("base", i)) for i in range(4)]
        stats[mode] = {
            "groups": ratios,
            "cost": median(ratios),
            "control": summary(values("base")),
            "candidate": summary(values(mode)),
        }
        print(mode, stats[mode]["cost"], flush=True)
    doc = {
        "seed": seed,
        "state": meta,
        "board": snap.saved.board(),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "source": train.source(),
        "script": sha256(Path(__file__).read_bytes()).hexdigest(),
        "key_schedule": signature,
        "replays": REPS,
        "reverse": reverse,
        "orders": ORDERS,
        "scores": {k: c[2] for k, c in cases.items()},
        "samples": rows,
        "stats": stats,
    }
    with output.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=(711, 712))
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with snap.saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        run(a.root, a.output, a.seed)
