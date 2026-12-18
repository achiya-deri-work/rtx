"""Paired CUDA graph replay of public RTX FA4, upstream #3109, and native Torch FA2.

Run from the RTX root, e.g. python benchmarks/bench_rtx_fa4.py
--fa4-source /path/to/06464389 --output /tmp/attention.json
"""
import argparse
import hashlib
import importlib.machinery
import importlib.metadata
import itertools
import json
import math
import multiprocessing
import os
import random
import statistics
import sys
import time
import traceback
import types
import uuid
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch


PIN = "064643897f27c3d7b2058743d9e4dbdbf0d66325"
# SHA256 of (repo-relative path + NUL + binary SHA256) for all 68 sorted CuTe .py files.
PIN_DIGEST = "cc60a4442c2e3b082dde3c866853d0d938349fa9d12b85225523baae2ef538cd"
BACKENDS = ("rtx", "fa4", "fa2")
RTX_MODES = ("rtx", "rtx_zero_sink", "rtx_tensor_sink")
PHASES = ("forward", "training")


@dataclass(frozen=True)
class Case:
    packed: bool
    q_lengths: tuple[int, ...]
    k_lengths: tuple[int, ...]
    hq: int
    hkv: int
    d: int
    causal: bool
    scale: float | None = None


SMOKE_CASES = {
    "dense_mha64": Case(False, (257, 257), (257, 257), 8, 8, 64, False, 1.0),
    "dense_gqa128_long": Case(False, (1536,), (1536,), 8, 2, 128, True),
    "packed_detector64": Case(True, (96, 192), (173, 257), 8, 8, 64, False, 1.0),
    "packed_gqa128": Case(True, (129, 257), (129, 257), 8, 2, 128, True),
    "packed_gqa128_fallback": Case(True, (1, 1024), (1, 1024), 8, 2, 128, True),
}


# Equal token budgets expose the effect of the length distribution on attention work.
PACKED_LENGTHS = {
    "2k": (512, 2048, 641, 1919, 768, 1792, 895, 1665,
           1023, 1537, 1088, 1472, 1153, 1407, 1216, 1344),
    "8k": (8192, 16, 4096, 48, 2048, 96, 1536, 128,
           1024, 224, 768, 320, 640, 384, 512, 448),
}
PACKED_CASES = {}
SCREEN_CASES = list(SMOKE_CASES)
for profile_index, (profile, lengths) in enumerate(PACKED_LENGTHS.items()):
    for causal, gqa, wide in itertools.product((False, True), repeat=3):
        d = 128 if wide else 64
        key = f"b16_{profile}_{'causal' if causal else 'bidi'}_{'gqa' if gqa else 'mha'}{d}"
        PACKED_CASES[key] = Case(True, lengths, lengths, 8, 2 if gqa else 8, d, causal)
        # Half fraction: all eight mask/head/width combinations appear once,
        # and every pair of the four factors is covered in the routine screen.
        if (int(causal) + int(gqa) + int(wide)) % 2 == profile_index:
            SCREEN_CASES.append(key)
# Separately stress total tokens with 16 genuinely long sequences. Four cases
# cover every pair of mask, head grouping and width at this larger batch size.
LONG_LENGTHS = (2048, 4096, 2175, 3969, 2305, 3839, 2432, 3712,
                2559, 3585, 2688, 3456, 2817, 3327, 2944, 3200)
LONG_CASES = {
    "b16_4k_bidi_mha128": Case(True, LONG_LENGTHS, LONG_LENGTHS, 8, 8, 128, False),
    "b16_4k_bidi_gqa64": Case(True, LONG_LENGTHS, LONG_LENGTHS, 8, 2, 64, False),
    "b16_4k_causal_mha64": Case(True, LONG_LENGTHS, LONG_LENGTHS, 8, 8, 64, True),
    "b16_4k_causal_gqa128": Case(True, LONG_LENGTHS, LONG_LENGTHS, 8, 2, 128, True),
}
SCREEN_CASES.extend(("b16_4k_bidi_mha128", "b16_4k_causal_gqa128"))
# Keep supplemental cases after the release corpus to preserve its input seeds.
CLUSTERED_LENGTHS = (768, 1024, 785, 1007, 803, 989, 820, 972,
                     839, 953, 857, 935, 874, 918, 891, 901)
MIDRANGE_CASES = {
    "dense_b8_512_bidi_mha64": Case(False, (512,) * 8, (512,) * 8, 8, 8, 64, False),
    "dense_b4_1024_causal_gqa128": Case(False, (1024,) * 4, (1024,) * 4, 8, 2, 128, True),
    "packed_b16_768_1024_causal_mha128": Case(
        True, CLUSTERED_LENGTHS, CLUSTERED_LENGTHS, 8, 8, 128, True,
    ),
}
CASES = {**SMOKE_CASES, **PACKED_CASES, **LONG_CASES, **MIDRANGE_CASES}
SUITES = {
    "screen": SCREEN_CASES,
    "smoke": list(SMOKE_CASES),
    "packed16": [*PACKED_CASES, *LONG_CASES],
    "long16": list(LONG_CASES),
    "midrange": list(MIDRANGE_CASES),
    "sink16": ["b16_2k_bidi_mha64", "b16_2k_causal_gqa128",
               "b16_8k_causal_mha128", "b16_8k_bidi_gqa64"],
}


def source_digest(root, subdir):
    digest = hashlib.sha256()
    for path in sorted((root / subdir).rglob("*.py"), key=lambda p: p.as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def candidate_provenance(root):
    """Track native source/binaries and runtime dispatch knobs in addition to Python source."""
    extensions = {".so", ".cu", ".cuh", ".cpp", ".c", ".cc", ".h", ".hpp", ".ptx", ".cubin", ".fatbin"}
    native = hashlib.sha256()
    for path in sorted((root / "rtx").rglob("*")):
        if path.is_file() and (path.suffix in extensions or ".so." in path.name):
            native.update(path.relative_to(root).as_posix().encode() + b"\0")
            with path.open("rb") as f:
                native.update(hashlib.file_digest(f, "sha256").digest())
    # Hash values so run identity distinguishes private experimental overrides
    # without publishing paths or environment contents.
    knobs = {
        key: hashlib.sha256(value.encode()).hexdigest() for key, value in os.environ.items()
        if (key.startswith(("RTX_FA4_", "FLASH_ATTENTION_", "FA_DISABLE_"))
            or key in ("CUTE_DSL_ARCH", "CUTE_DSL_PTXAS_PATH", "NVIDIA_TF32_OVERRIDE"))
        and "CACHE" not in key
    }
    return {"rtx_native_sha256": native.hexdigest(), "dispatch_env_sha256": knobs}


def backend_api(name, args):
    import torch
    from torch.nn import attention

    if name in RTX_MODES:
        sys.path.insert(0, str(args.rtx_source))
        import rtx

        path = Path(rtx.__file__).resolve()
        if path != args.rtx_source / "rtx/__init__.py":
            raise RuntimeError(f"RTX loaded from {path}")
        return rtx.flash_attention, {"module": str(path), "rtx_py_sha256": source_digest(args.rtx_source, "rtx"),
                                     **candidate_provenance(args.rtx_source)}

    if name == "fa4":
        root = args.fa4_source
        digest = source_digest(root, "flash_attn/cute")
        if digest != PIN_DIGEST:
            raise ValueError(f"{root}/flash_attn/cute differs from {PIN}, digest {digest}")
        # A full upstream checkout's top-level __init__ imports the separate FA2 extension.
        package = types.ModuleType("flash_attn")
        package.__path__ = [str(root / "flash_attn")]
        package.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules["flash_attn"] = package
        from flash_attn.cute import interface

        def call(q, k, v, *, causal, scale, **packed):
            entry = interface.flash_attn_varlen_func if packed else interface.flash_attn_func
            return entry(q, k, v, softmax_scale=scale, causal=causal, **packed)[0]

        return call, {"module": str(interface.__file__), "pin": PIN, "cute_py_sha256": digest}

    from torch.nn.attention.varlen import varlen_attn

    if attention.current_flash_attention_impl() is not None:
        raise RuntimeError("Native FA2 requires the default Torch Flash implementation")
    def call(q, k, v, *, causal, scale, **packed):
        gqa = q.shape[-2] != k.shape[-2]
        if packed:
            return varlen_attn(
                q, k, v, packed["cu_seqlens_q"], packed["cu_seqlens_k"],
                packed["max_seqlen_q"], packed["max_seqlen_k"],
                scale=scale, window_size=(-1, 0) if causal else (-1, -1), enable_gqa=gqa,
            )
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=causal, scale=scale, enable_gqa=gqa,
        )
        return out.transpose(1, 2)

    return call, {"module": str(torch.__file__), "sdp_backend": "FLASH_ATTENTION", "flash_impl_override": None}


def input_data(case, seed):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(seed)
    def draw(lengths, heads):
        shape = (sum(lengths),) if case.packed else (len(lengths), lengths[0])
        return torch.randn((*shape, heads, case.d), dtype=torch.bfloat16, device="cuda", generator=generator)

    q = draw(case.q_lengths, case.hq)
    if case.scale == 1.0:
        q.mul_(case.d ** -0.5)  # detector Q already carries the head scale
    inputs = (q, draw(case.k_lengths, case.hkv), draw(case.k_lengths, case.hkv))
    for tensor in inputs:
        tensor.requires_grad_()
    kw = dict(causal=case.causal, scale=case.scale)
    if case.packed:
        def offsets(lengths):
            return torch.tensor(list(itertools.accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
        cuq = offsets(case.q_lengths)
        cuk = cuq if case.q_lengths == case.k_lengths else offsets(case.k_lengths)
        kw.update(cu_seqlens_q=cuq, cu_seqlens_k=cuk, max_seqlen_q=max(case.q_lengths), max_seqlen_k=max(case.k_lengths))
    return inputs, draw(case.q_lengths, case.hq), kw


def oracle(case, inputs, dout):
    import torch

    q, k, v = (t.detach().float().requires_grad_(dout is not None) for t in inputs)
    def segments(t, lengths):
        return t.split(lengths) if case.packed else t.unbind()
    outputs = []
    scale = case.d ** -0.5 if case.scale is None else case.scale
    for qs, ks, vs in zip(segments(q, case.q_lengths), segments(k, case.k_lengths), segments(v, case.k_lengths)):
        keys = ks.transpose(0, 1).repeat_interleave(case.hq // case.hkv, 0)
        values = vs.transpose(0, 1).repeat_interleave(case.hq // case.hkv, 0)
        scores = (qs.transpose(0, 1) @ keys.transpose(1, 2)) * scale
        if case.causal:
            mask = torch.ones_like(scores[0], dtype=torch.bool).triu(1 + len(ks) - len(qs))
            scores = scores.masked_fill(mask, -math.inf)
        if case.causal and len(qs) > len(ks):
            # A bottom-right causal prefix can have no visible keys. Set its
            # weight and derivative to zero without taking softmax of all -inf.
            visible = (~mask).any(-1, keepdim=True)
            weights = torch.where(visible, scores, 0.0).softmax(-1) * visible
        else:
            weights = scores.softmax(-1)
        outputs.append((weights @ values).transpose(0, 1))
    out = torch.cat(outputs) if case.packed else torch.stack(outputs)
    if dout is None:
        return (out,)
    return (out.detach(), *torch.autograd.grad(out, (q, k, v), dout.float()))


def graph_kernels(graph):
    """Read function names from the CUDA graph that we actually replay, without CUPTI."""
    from cuda.bindings import driver

    def checked(result):
        if result[0] != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA graph introspection failed: {result[0]}")
        return result[1:]
    raw = graph.raw_cuda_graph()
    _, count = checked(driver.cuGraphGetNodes(raw))
    nodes, _ = checked(driver.cuGraphGetNodes(raw, numNodes=count))
    names = []
    for node in nodes:
        (kind,) = checked(driver.cuGraphNodeGetType(node))
        if kind == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            (params,) = checked(driver.cuGraphKernelNodeGetParams(node))
            (name,) = checked(driver.cuFuncGetName(params.func))
            names.append(name.decode() if isinstance(name, bytes) else name)
    return names


def prepare(name, api, case, seed, phases=PHASES):
    import torch

    inputs, dout, kw = input_data(case, seed)
    variables = inputs
    sink = None
    if name == "rtx_zero_sink":
        sink = 0.0
    elif name == "rtx_tensor_sink":
        # Center each sequence's sink near its real-key log mass.
        q = inputs[0]
        rng = torch.Generator(device=q.device).manual_seed(seed + 1)
        sink = torch.randn(q.shape[:-1], device=q.device, dtype=torch.float32, generator=rng)
        for rows, nk in zip(sink.reshape(-1, case.hq).split(case.q_lengths), case.k_lengths, strict=True):
            rows.add_(math.log(max(1, nk)))
        sink.requires_grad_()
        variables = (*inputs, sink)
    if sink is not None:
        kw["sink_logit"] = sink

    def forward():
        return api(*inputs, **kw)
    def training():
        out = forward()
        return (out, *torch.autograd.grad(out, variables, dout))

    torch.cuda.synchronize()
    graphs, outputs, info = {}, {}, {}
    if name in BACKENDS:
        # Hash logical operands, including packed offsets, outside timing.
        # Bound the host transfer buffer even for long packed batches.
        sha = hashlib.sha256()
        for t in (*inputs, dout, *(x for x in kw.values() if torch.is_tensor(x))):
            sha.update(repr((tuple(t.shape), tuple(t.stride()), str(t.dtype))).encode() + b"\0")
            for block in t.detach().contiguous().view(torch.uint8).reshape(-1).split(4 << 20):
                sha.update(block.cpu().numpy())
        info["inputs_sha256"] = sha.hexdigest()
        info["dtype"] = str(inputs[0].dtype)

    # Instrument only first hits, including retrieval/compilation inside cute.compile.
    for phase in phases:
        fn = {"forward": forward, "training": training}[phase]
        compile_ms = []
        context = nullcontext()
        if name != "fa2":
            import cutlass.cute as cute
            original = cute.compile
            def measured(*args, **kwargs):
                start = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    compile_ms.append((time.perf_counter() - start) * 1000)
            context = patch.object(cute, "compile", measured)

        start = time.perf_counter()
        with context:
            fn()
            torch.cuda.synchronize()
        first_ms = (time.perf_counter() - start) * 1000
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        start = time.perf_counter()
        with torch.cuda.graph(graph):
            captured = fn()
        graph.instantiate()
        torch.cuda.synchronize()
        capture_ms = (time.perf_counter() - start) * 1000
        graph.replay()
        torch.cuda.synchronize()
        kernels = graph_kernels(graph)
        if name == "fa2":
            for pattern in (("flash_fwd",) if phase == "forward" else ("flash_fwd", "flash_bwd")):
                if not any(pattern in kernel for kernel in kernels):
                    raise RuntimeError(f"Expected native FA2 {pattern} in {kernels}")
        graphs[phase] = graph
        outputs[phase] = captured
        info[phase] = {"first_call_wall_ms": first_ms, "cute_compile_calls_ms": compile_ms,
                       "capture_instantiate_wall_ms": capture_ms, "cuda_kernel_symbols": kernels}

    oracle_dout = dout if "training" in phases else None
    if sink is not None or max(case.q_lengths + case.k_lengths) >= 2048:
        if __package__:
            from .qualify_fa4_numerics import reference
        else:
            from qualify_fa4_numerics import reference
        expected = reference(case, inputs, oracle_dout, sink, chunk_size=128)
    else:
        expected = oracle(case, inputs, oracle_dout)
    def error(actual, reference):
        delta = (actual.detach().float() - reference).norm() / reference.norm().clamp_min(1e-12)
        value = delta.item()
        if not math.isfinite(value) or value > 0.025:
            raise RuntimeError(f"{name} exceeded FP32 oracle relative L2: {value}")
        return value
    if "forward" in outputs:
        info["forward"]["relative_l2"] = {"o": error(outputs["forward"], expected[0])}
    if "training" in outputs:
        names = ("o", "dq", "dk", "dv", "dsink") if torch.is_tensor(sink) else ("o", "dq", "dk", "dv")
        info["training"]["relative_l2"] = {
            key: error(a, b) for key, a, b in zip(names, outputs["training"], expected, strict=True)
        }
    return graphs, [inputs, dout, kw, *outputs.values()], info


TIMING_PROTOCOL = "balanced-permutations-prewarm-v2"


def timing_orders(arms, pairs, rng):
    """For three arms, each six blocks contains all permutations and three distinct turnarounds."""
    orders = []
    while pairs > 0:
        base = rng.sample(arms, len(arms))
        count = min(pairs, 3) if len(base) == 3 else 1
        for offset in range(count):
            order = base[offset:] + base[:offset]
            orders.extend((order, order[::-1]))
        pairs -= count
    return orders


def warmup_plan(pilot_us, min_ms):
    if any(not math.isfinite(t) or t <= 0 for t in pilot_us.values()):
        raise ValueError(f"Invalid CUDA-event pilot times: {pilot_us}")
    # Never reduce the preceding four replays. Use a common approximate GPU
    # duration so short graphs also have a warm context before measurement.
    target = max(1000 * min_ms, 4 * max(pilot_us.values()))
    return target / 1000, {a: max(4, min(4096, round(target / t))) for a, t in pilot_us.items()}


def worker(name, args, pipe):
    try:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("highest")
        api, meta = backend_api(name, args)
        props = torch.cuda.get_device_properties(0)
        # Event allocation is lazy; prime and reuse the three handles so host
        # allocation does not create gaps in short replay blocks.
        warm_start, begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        for event in (warm_start, begin, end):
            event.record()
        end.synchronize()
        versions = {}
        for dist in ("nvidia-cutlass-dsl", "quack-kernels", "triton", "cuda-bindings"):
            try:
                versions[dist] = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                pass
        pipe.send(dict(meta, torch=torch.__version__, cuda=torch.version.cuda, device=props.name,
                       gpu_uuid=str(props.uuid), capability=[props.major, props.minor], sms=props.multi_processor_count,
                       visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), versions=versions))
        context = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if name == "fa2" else nullcontext()
        with context:
            while True:
                cmd, *args_ = pipe.recv()
                if cmd == "stop":
                    return
                if cmd == "case":
                    graphs = keep = None
                    torch.cuda.empty_cache()
                    key, seed = args_
                    graphs, keep, info = prepare(name, api, CASES[key], seed, args.phases)
                    torch.cuda.empty_cache()  # release oracle workspace before preparing the next backend
                    pipe.send(info)
                else:
                    phase, reps, warm_reps = args_
                    graph = graphs[phase]
                    warm_start.record()
                    for _ in range(warm_reps):
                        graph.replay()
                    begin.record()
                    for _ in range(reps):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    pipe.send((begin.elapsed_time(end) * 1000 / reps, warm_start.elapsed_time(begin)))
    except BaseException:
        pipe.send({"error": traceback.format_exc()})
    finally:
        pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtx-source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fa4-source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", choices=PHASES, help="capture and time a single phase (default: both)")
    parser.add_argument("--backends", choices=(*BACKENDS, *RTX_MODES[1:]), nargs="+")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--suite", choices=SUITES, default="screen",
                           help="screen: five base cases and ten batch-16 cases; packed16: all twenty release "
                                "batch-16 cases; midrange: three supplemental training workloads")
    selection.add_argument("--cases", choices=CASES, nargs="+")
    parser.add_argument("--pairs", type=int, default=3, help="shuffled order and reverse per pair")
    parser.add_argument("--order-seed", type=int, default=41, help="change timing order independently of the input seed")
    parser.add_argument("--replays", type=int, default=8, help="replays in each CUDA event block")
    parser.add_argument("--min-prewarm-ms", type=float, default=10.0,
                        help="minimum target GPU prewarm time before each CUDA-event sample")
    args = parser.parse_args()
    args.phases = (args.phase,) if args.phase else PHASES
    if not math.isfinite(args.min_prewarm_ms) or args.min_prewarm_ms < 0:
        parser.error("--min-prewarm-ms must be finite and nonnegative")
    if args.cases is None:
        args.cases = SUITES[args.suite]
    if args.backends is None:
        args.backends = RTX_MODES if args.suite == "sink16" else BACKENDS
    if args.pairs < 1 or args.replays < 1 or len(set(args.backends)) != len(args.backends):
        parser.error("positive --pairs/--replays and distinct --backends are required")
    args.rtx_source = args.rtx_source.resolve()
    if args.fa4_source:
        args.fa4_source = args.fa4_source.resolve()
    if "fa4" in args.backends and not args.fa4_source:
        parser.error("--fa4-source is required for the upstream baseline")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    workers = {}
    result = {"command": [sys.executable, *sys.argv], "run_id": uuid.uuid4().hex, "seed": 1234, "order_seed": args.order_seed,
              "pairs": args.pairs, "replays": args.replays, "timing_protocol": TIMING_PROTOCOL,
              "min_prewarm_ms": args.min_prewarm_ms, "phases": list(args.phases), "environment": {}, "cases": {}}
    def save():
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temp.replace(args.output)
    def receive(name):
        value = workers[name][1].recv()
        if isinstance(value, dict) and "error" in value:
            raise RuntimeError(f"{name}: {value['error']}")
        return value
    def request(name, *message):
        workers[name][1].send(message)
        return receive(name)

    rng = random.Random(result["order_seed"])
    try:
        for name in args.backends:
            conn, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(name, args, child))
            proc.start()
            child.close()
            workers[name] = proc, conn
            result["environment"][name] = receive(name)
        for key in args.cases:
            seed = result["seed"] + list(CASES).index(key)
            row = result["cases"][key] = {"shape": asdict(CASES[key]), "seed": seed, "setup": {}, "phases": {}}
            for name in args.backends:
                print(f"{key}: preparing {name}", flush=True)
                row["setup"][name] = request(name, "case", key, seed)
                save()
            for phase in args.phases:
                orders = timing_orders(args.backends, args.pairs, rng)
                # Use a separate pilot with a common number of replays. None
                # of its samples enters the release score.
                pilot = {name: request(name, "time", phase, 4, 4)[0] for name in orders[-1]}
                target_ms, warm_reps = warmup_plan(pilot, args.min_prewarm_ms)
                samples = {name: [] for name in args.backends}
                prewarm = {name: [] for name in args.backends}
                for sequence in orders:
                    for name in sequence:
                        us, warm_ms = request(name, "time", phase, args.replays, warm_reps[name])
                        samples[name].append(us)
                        prewarm[name].append(warm_ms)
                median = {name: statistics.median(times) for name, times in samples.items()}
                speedup = {}
                if "rtx" in samples:
                    speedup = {name: statistics.median(b / a for a, b in zip(samples["rtx"], times))
                               for name, times in samples.items() if name != "rtx"}
                row["phases"][phase] = dict(order=orders, samples_us=samples, median_us=median,
                                             paired_rtx_speedup_vs=speedup, pilot_us=pilot,
                                             prewarm_target_ms=target_ms, warm_replays=warm_reps, prewarm_ms=prewarm)
                save()
                print(key, phase, median, flush=True)
        result["complete"] = True
        save()
    except Exception:
        result["error"] = traceback.format_exc()
        save()
        raise
    finally:
        for proc, conn in workers.values():
            if proc.is_alive():
                try:
                    conn.send(("stop",))
                except (BrokenPipeError, ConnectionResetError):
                    pass
            conn.close()
        for proc, _ in workers.values():
            proc.join()


if __name__ == "__main__":
    main()
