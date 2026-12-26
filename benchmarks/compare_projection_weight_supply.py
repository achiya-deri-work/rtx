"""Price a packed D512 W on both sides with the registered backward graphs.

A diagnostic for an optimizer or gradient-accumulation producer. Every replay
packs a fresh X. 'ready' assumes the packed W already exists. 'refresh'
executes the weight conversion in the timed forward, ahead of X packing.
The fresh controls run the registered joint pack. No optimizer is simulated.
"""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from rtx import fp8
from rtx.configs.nvfp4 import NVFP4Problem
from rtx.fp4 import _packed_fp4_view
from rtx.kernels import projection_pipeline as pipe

from . import compare_projection_turns as registered
from . import probe_projection_xfirst as study
from .compare_situ_backward import ORDERS
from .compare_situ_mx import speed
from .probe_projection_handoff import _pack_pair_fake
from .tune_eden_projection import schedules

X_PLAN = (4, 7168, 4)
PAIRS = {
    "fresh": ("mx_fresh", "nv_fresh"),
    "ready": ("mx_ready", "nv_ready"),
    "refresh": ("mx_refresh", "nv_refresh"),
    "nv_saved": ("nv_fresh", "nv_ready"),
    "mx_saved": ("mx_fresh", "mx_ready"),
    "nv_split": ("nv_fresh", "nv_refresh"),
    "mx_split": ("mx_fresh", "mx_refresh"),
}


class WPack(study.NativePack):
    pack_warps = 4
    trigger = False


def prepared_nv(x, w):
    qx, sx, qw, sw, f = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
    out = torch.empty_like(x)
    product = pipe.compile_product(
        NVFP4Problem(4096, 512, 512), registered.FRONT_PACK.gemm(), x.device.index
    )
    args = (
        _packed_fp4_view(qx),
        _packed_fp4_view(qw),
        sx.view(-1, 4, 1024),
        sw.view(-1, 4, 1024),
        out,
        f,
    )
    xop = study.XFirst(512, True, *X_PLAN)
    wop = WPack(512, True)

    def refresh():
        pipe.launch(wop, 0, 512, x, w, f, qx, sx, qw, sw)

    def apply():
        pipe.launch(xop, 4096, 0, x, w, f, qx, sx, qw, sw)
        product(*args)
        return out

    return refresh, apply, (qw, sw)


def prepared_mx(x, w):
    config, _ = schedules(1, fp8.MXFP8Problem(4096, 512, 512))
    wc = config.resolved_weight_quant()
    weight = fp8.quantize_mxfp8(w, config=wc)
    quant = fp8.compile_mxfp8_quant(512, 512, wc)
    data = fp8.mxfp8_qdata_2d(weight)
    scales = fp8.mxfp8_scales_for_kernel(weight)
    key = fp8._intern_prequant_config(config)
    out = torch.empty_like(x)

    def refresh():
        quant(w, data, scales)

    def apply():
        fp8._launch_weight_prequant_out(x, weight, key, out)
        return out

    return refresh, apply, (data, scales)


@torch.no_grad()
def capture(key, inputs, graphs):
    # Keep the closures alive through every replay. The only saved
    # operands for either original backward are the BF16 inputs.
    ops = [(prepared_mx if key == "mx" else prepared_nv)(x, w) for x, w, _ in inputs]
    for refresh, apply, _ in ops:
        refresh()
        apply()
    result = {}
    for mode in ("ready", "refresh"):
        result[mode] = {}
        for n in (1, 8):
            graph = torch.cuda.CUDAGraph()
            outputs = []
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                for refresh, apply, _ in ops[:n]:
                    if mode == "refresh":
                        refresh()
                    outputs.append(apply())
            _, back, _, grad = graphs[n]
            result[mode][n] = graph, back, tuple(outputs), grad
    return ops, result


@torch.no_grad()
def check(inputs, arms, ops, seed):
    torch.manual_seed(seed)
    for x, w, dy in inputs:
        x.normal_()
        w.normal_(std=0.02)
        dy.normal_(std=0.01)
    state = torch.cuda.get_rng_state()
    for key in ("mx", "nv"):
        for n in (1, 8):
            for mode in ("fresh", "ready", "refresh"):
                f, b, out, g = arms[f"{key}_{mode}"][n]
                for refresh, _, weights in ops[key][:n]:
                    for buf in weights:
                        buf.view(torch.uint8).fill_(83)
                    if mode == "ready":
                        refresh()
                torch.cuda.set_rng_state(state)
                f.replay()
                b.replay()
                values = (*out, *(v for pair in g for v in pair))
                if mode == "fresh":
                    expected = torch.cuda.get_rng_state()
                    assert (not torch.equal(expected, state)) == (key == "nv")
                    assert all(t.isfinite().all() for t in values)
                    ref = [v.clone() for v in values]
                else:
                    assert torch.equal(expected, torch.cuda.get_rng_state())
                    for i, (a, z) in enumerate(zip(values, ref, strict=True)):
                        assert torch.equal(a.view(torch.uint8), z.view(torch.uint8)), (
                            key,
                            n,
                            mode,
                            seed,
                            i,
                        )


def measure(arms, n, reverse):
    # Rotate pairings within every slot. Four groups per comparison.
    reps = 12
    trials = {k: [] for k in PAIRS}
    names = list(PAIRS)[:: -1 if reverse else 1]
    for i, order in enumerate(("AB" * 4, *ORDERS)):
        if i > 1:
            time.sleep(4)
        for rows in trials.values():
            rows.append([])
        for slot, c in enumerate(order):
            side = int((c == "B") ^ reverse)
            idx = (slot + i) % len(names)
            for label in names[idx:] + names[:idx]:
                f, b, _, _ = arms[PAIRS[label][side]][n]
                events = [
                    tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
                    for _ in range(reps)
                ]
                for a, m, z in events:
                    a.record()
                    f.replay()
                    m.record()
                    b.replay()
                    z.record()
                events[-1][-1].synchronize()
                trials[label][-1].append(
                    [
                        "nv" if side else "mx",
                        *[
                            sum(row[u].elapsed_time(row[v]) for row in events) / reps
                            for u, v in ((0, 1), (1, 2), (0, 2))
                        ],
                    ]
                )
    result = {}
    for label, (_, *groups) in trials.items():
        ratios, summary = speed(groups)
        ms = {
            k: [median(r[i] for g in groups for r in g if r[0] == k) for i in (1, 2, 3)]
            for k in ("mx", "nv")
        }
        print(label, n, summary, flush=True)
        result[label] = {
            "groups": groups,
            "ms": ms,
            "ratios": ratios,
            "speedup": summary,
            "replays_per_sample": reps,
        }
    return result


def run(reverse):
    torch.manual_seed(1321)
    inputs = [
        tuple(
            torch.randn(rows, 512, device="cuda")
            .mul_(s)
            .bfloat16()
            .requires_grad_(j < 2)
            for j, (rows, s) in enumerate(((4096, 1), (512, 0.02), (4096, 0.01)))
        )
        for _ in range(8)
    ]
    assert len({t.data_ptr() for ts in inputs for t in ts}) == 24
    arms, ops = {}, {}
    for key in ("nv", "mx") if reverse else ("mx", "nv"):
        graphs = registered.capture("early" if key == "nv" else "mx", inputs, (1, 8))
        arms[key + "_fresh"] = graphs
        ops[key], modes = capture(key, inputs, graphs)
        arms.update({key + "_" + k: v for k, v in modes.items()})
    for seed in (1322, 1323, 1324):
        check(inputs, arms, ops, seed)
    before = torch.cuda.memory_allocated()
    results = {n: measure(arms, n, reverse) for n in ((8, 1) if reverse else (1, 8))}
    growth = torch.cuda.memory_allocated() - before
    check(inputs, arms, ops, 1325)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "source": {
            **study.sources(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(Path, (__file__, fp8.__file__, registered.__file__))
            },
        },
        "grad": registered.registered.CONFIG,
        "nv": registered.FRONT_PACK.key,
        "mx": 1,
        "x_only": X_PLAN,
        "reverse": reverse,
        "results": results,
        "growth": growth,
        "comparisons": PAIRS,
        "packed_bytes": {
            k: sum(t.numel() * t.element_size() for t in v[0][2])
            for k, v in ops.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.reverse)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
