"""Prospective single-build pools. Keep all measurements outside the runtime store."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import torch

from . import tuning_regression as panel
from .profile_tuning_startup import Trace
from rtx.autotune.measurement import measure_graph_batches
from rtx.autotune.outcomes import raise_if_fatal_device_context_error

SEED = 122203
# Hold out complete head counts and complete output widths, including new
# token counts. The second device sees only the test split.
SHAPES = {
    "qk": {
        "train": [(m, h, d) for d in (32, 64, 128) for h in (4, 8, 16, 32)
                  for m in (1024, 8192)],
        "test": [(m, h, d) for d in (32, 64, 128) for h in (6, 12, 24)
                 for m in (2048, 6144)],
    },
    "gemm": {
        "train": [(m, n, k) for m in (512, 2048, 8192) for n in (256, 512, 1024, 2048)
                  for k in (512, 1536)],
        "test": [(m, n, k) for m in (1024, 4096, 6144) for n in (384, 768, 1536)
                 for k in (768, 1024)],
    },
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def qk_pool(shape, rng):
    from rtx.autotune.qk_prologue import QKPrologueConfig, _backward_candidates
    base = list(_backward_candidates(*shape))
    # Whole, unmodified structural sequence, then two legal grouped variants.
    extras = [QKPrologueConfig(r, w, h, "grouped")
              for h in (2, 4) for w in (2, 4, 8) for r in (4, 8)
              if QKPrologueConfig(r, w, h, "grouped") not in base]
    return [(dict(c._asdict()), "opening", 1.) for c in base] + [
        (dict(c._asdict()), "random", 2 / len(extras)) for c in rng.sample(extras, 2)], {}


def gemm_pool(shape, rng):
    from collections import Counter
    from dataclasses import replace
    from rtx.autotune.adapters import make_mxfp8_fully_prequant_adapter
    from rtx.configs import MXFP8FullyPrequantConfig
    from rtx.configs.pingpong import pingpong_config
    from rtx.inference_autotune import MXFP8_FULLY_PREQUANT_SEARCH_SPACE, _layout_updates_for
    from rtx.kernels.mxfp8 import MXFP8Problem

    axes = dict(MXFP8_FULLY_PREQUANT_SEARCH_SPACE)
    axes["layout_transport"] = _layout_updates_for(
        axes, activation_layout="row_major", weight_layout="row_major")
    adapter = make_mxfp8_fully_prequant_adapter(
        MXFP8Problem(*shape), None, axes=axes,
        device=dict(capability=[12, 0], shared_memory_per_block_optin=101376))
    default = MXFP8FullyPrequantConfig()
    initial = next(c for u in axes["layout_transport"]
                   if not adapter.rejection(c := adapter.update_fn(default, "layout_transport", u)))
    chosen = {}
    rejected = Counter()

    def add(c, source):
        reason = adapter.rejection(c)
        if reason:
            rejected[str(reason[1])] += 1
        else:
            chosen.setdefault(c, source)

    add(initial, "initial")
    for axis, _, c in adapter.neighbors(initial):
        add(c, "local")
        if len(chosen) == 3:
            break
    add(replace(initial, gemm=pingpong_config(layout="row_major")), "pingpong")
    for axis in ("gemm_geometry", "gemm_stages", "mma_schedule", "raster_group"):
        for patch in axes[axis]:
            add(adapter.update_fn(initial, axis, patch), axis)
    # Fixed legal geometry contrasts plus a uniform draw without replacement.
    options = list(chosen)
    keep = options[:10]
    tail = options[len(keep):]
    count = min(6, len(tail))
    return [(adapter.serialize(c), chosen[c], 1.) for c in keep] + [
        (adapter.serialize(c), "random_" + chosen[c], count / len(tail))
        for c in rng.sample(tail, count)], dict(rejected)


def gemm_fixture(shape):
    from cutlass.base_dsl.compiler import Compiler
    from rtx.configs.inference import canonical_packing_quant
    from rtx.inference_autotune import fully_prequant_config_from_dict
    from rtx.inference_experiments import _materialize, mxfp8_qdata_2d, mxfp8_scales_for_kernel
    from rtx.kernels.mxfp8 import MXFP8Problem
    from rtx.kernels.mxfp8_gemm import compile_mxfp8_gemm

    m, n, k = shape
    def operands(rows):
        src = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * .2
        packed = _materialize(src, canonical_packing_quant("row_major"))
        q, s = mxfp8_qdata_2d(packed), mxfp8_scales_for_kernel(packed)
        return q, s, (q.float().view(rows, -1, 32) * s.float()[..., None]).view(rows, k)

    x, sx, dx = operands(m)
    w, sw, dw = operands(n)
    expected = (dx @ dw.T).bfloat16()
    problem = MXFP8Problem(*shape)

    def prepare(config):
        c = fully_prequant_config_from_dict(config)
        if c.rejection(problem) or c.operand_scale_layouts != ("row_major", "row_major"):
            raise ValueError("invalid packed specialization")
        fn = compile_mxfp8_gemm(problem, c.gemm)
        out = torch.empty_like(expected)
        def run():
            fn(x, w, sx, sw, out)
            return out
        delta = (run().float() - expected.float()).abs()
        if not torch.isfinite(delta).all() or delta.norm() > .003 * expected.float().norm():
            raise RuntimeError("GEMM reference mismatch")
        return run, delta.max().item()

    return prepare, {"cute_passes": Compiler.compile}


def pool(family, shape):
    rng = random.Random(SEED + int(digest(shape)[:8], 16))
    configs, rejected = (qk_pool if family == "qk" else gemm_pool)(shape, rng)
    candidates = [dict(config=c, origin=origin, probability=p, id=digest(c)[:20])
                  for c, origin, p in configs]
    if len({c["id"] for c in candidates}) != len(candidates) or len(candidates) < 8:
        raise RuntimeError("invalid candidate pool")
    order = list(range(len(candidates)))
    rng.shuffle(order)
    return dict(shape=list(shape), candidates=candidates, rejected=rejected, order=order)


def qk_fixture(shape):
    import triton
    from rtx.autotune.qk_prologue import _backward_reference, _check_backward_outputs
    from rtx.kernels.qk_prologue import _backward, backward
    m, h, d = shape
    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    weight = torch.randn(h, d, device="cuda") * .05 + 1
    theta = torch.randn(m, d // 2, device="cuda")
    sine, cosine = theta.sin(), theta.cos()
    inv = torch.rsqrt(x.float().square().mean(-1) + 1e-6)
    ref = _backward_reference(dy, x, weight, sine, cosine, inv, None, None, 3, x.dtype)

    def prepare(config):
        def run():
            return backward(dy, weight, sine, cosine, inv, x, **config)
        return run, _check_backward_outputs(run(), ref)

    # This benchmark is a dedicated process. Reset only this JIT function,
    # since TOKENS may be dynamic and reused across different input lengths.
    _backward.device_caches.clear()
    return prepare, {"triton": triton.compile}


def sample(graph):
    times, meta = measure_graph_batches(graph, samples=7, calls_per_sample=5,
                                         device=torch.device("cuda"), min_batch_ms=2.)
    return dict(ms=statistics.median(times), samples=times,
                stationary=meta["sampling"]["collection"]["stationary"],
                retries=len(meta["rejected_batches"]))


def measure(prepare, targets, cfg):
    trace = Trace()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = time.perf_counter()
    with trace.watch({"prepare": prepare, **targets}):
        fn, error = prepare(cfg)
    report = trace.report()
    if report["build_count"] != 1:
        raise RuntimeError(f"expected exactly one build: {report['build_count']}")
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        owners = fn()
    finally:
        graph.capture_end()
    first = sample(graph)
    elapsed = time.perf_counter() - start
    return dict(seconds=elapsed, peak_bytes=torch.cuda.max_memory_allocated() - baseline,
                max_abs=error, build=report["builds"][0], first=first), (graph, owners, fn)


def collect(family, frozen, env, index):
    torch.manual_seed(SEED + index)
    before = panel.observe()
    prepare, targets = (qk_fixture if family == "qk" else gemm_fixture)(frozen["shape"])
    rows, owners = {}, {}
    for i in frozen["order"]:
        candidate = frozen["candidates"][i]
        try:
            rows[i], owners[i] = measure(prepare, targets, candidate["config"])
        except Exception as exc:
            raise_if_fatal_device_context_error(exc)
            # Never omit a failed build or replace it with another nominee.
            raise RuntimeError(f"measurement failed for {candidate}") from exc
    # Freeze the measurement and independent confirmation boundaries. The
    # second pass never affects the order or the first-pass selection.
    for i in reversed(frozen["order"]):
        rows[i]["second"] = sample(owners[i][0])
    for graph, _, _ in owners.values():
        graph.reset()
    return dict(pool=digest(frozen), env=env, before=before, after=panel.observe(),
                rows=[rows[i] for i in range(len(rows))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("family", choices=SHAPES)
    parser.add_argument("phase", choices=("freeze", "train", "test"))
    args = parser.parse_args()
    folder = args.root / args.family
    manifest = folder / "pools.json"
    if args.phase == "freeze":
        folder.mkdir(parents=True, exist_ok=False)
        panel.write(manifest, {s: [pool(args.family, shape) for shape in shapes]
                               for s, shapes in SHAPES[args.family].items()})
        return
    pools = json.loads(manifest.read_text())
    if args.phase == "test":
        lock = json.loads((folder / "orders.json").read_text())
        if lock["pools"] != digest(pools):
            raise ValueError("pool changed since ranking")
    env = panel.metadata()
    env.pop("uuid")
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        if args.phase == "test":
            # Separate process-wide compiler initialization from candidate cost.
            fixture, shape = ((qk_fixture, (512, 2, 32)) if args.family == "qk"
                              else (gemm_fixture, (128, 128, 128)))
            prepare, _ = fixture(shape)
            prepare(pool(args.family, shape)["candidates"][0]["config"])
            torch.cuda.synchronize()
            del prepare
        for i, frozen in enumerate(pools[args.phase]):
            path = folder / f"{args.phase}-{i:02d}.json"
            if path.exists():
                old = json.loads(path.read_text())
                if old["pool"] != digest(frozen) or old["env"] != env:
                    raise ValueError("incompatible resume")
                continue
            result = collect(args.family, frozen, env, i)
            panel.write(path, result)
            print(path.name, frozen["shape"], len(result["rows"]),
                  round(sum(r["seconds"] for r in result["rows"]), 2), flush=True)


if __name__ == "__main__":
    main()
