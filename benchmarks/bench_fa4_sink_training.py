"""Paired graph replay of fixed and supplied sinks in two RTX source/wheel install roots."""
import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import statistics
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from bench_rtx_fa4 import CASES as ATTENTION_CASES
from bench_rtx_fa4 import SUITES as ATTENTION_SUITES
from bench_rtx_fa4 import Case, graph_kernels, input_data, source_digest


HISTORICAL_CASES = {
    "packed": Case(True, (129, 257), (129, 257), 8, 2, 128, True),
    "dense": Case(False, (1024,), (1024,), 8, 8, 64, False),
}
SUITES = {"historical": list(HISTORICAL_CASES), "sink16": ATTENTION_SUITES["sink16"]}
CASES = {**ATTENTION_CASES, **HISTORICAL_CASES}
ARMS = ("baseline", "candidate")
PHASES = ("backward", "training")


def prepare(api, key, seed, mode, phases):
    import torch

    from qualify_fa4_numerics import metrics, reference

    case = CASES[key]
    qkv, dout, kw = input_data(case, seed)
    sink = 0.0
    variables = qkv
    if mode == "supplied":
        gen = torch.Generator(device="cuda").manual_seed(seed + 1)
        sink = torch.randn(qkv[0].shape[:-1], device="cuda", dtype=torch.float32, generator=gen)
        if key in HISTORICAL_CASES:
            sink.add_(math.log(max(case.k_lengths)))
        else:
            for rows, nk in zip(sink.reshape(-1, case.hq).split(case.q_lengths), case.k_lengths, strict=True):
                rows.add_(math.log(max(1, nk)))
        variables = (*qkv, sink.requires_grad_())
    digest = hashlib.sha256()
    for t in (*variables, dout, *(x for x in kw.values() if torch.is_tensor(x))):
        digest.update(t.detach().contiguous().view(torch.uint8).cpu().numpy())

    def forward():
        return api(*qkv, sink_logit=sink, **kw)

    # Backward-only capture reuses this autograd graph. Torch binds its
    # backward nodes to the forward stream, so create and capture it there.
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        saved_out = forward() if "backward" in phases else None

    def backward():
        return torch.autograd.grad(saved_out, variables, dout, retain_graph=True)

    def training():
        out = forward()
        return (out, *torch.autograd.grad(out, variables, dout))

    graphs = {}
    keep = [variables, dout, kw, saved_out]
    symbols = {}
    values, oracle_errors = {}, {}
    expected = reference(case, qkv, dout, sink, chunk_size=128)
    for phase in phases:
        fn = backward if phase == "backward" else training
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=capture_stream):
            outputs = fn()
        graph.instantiate()
        graph.replay()
        torch.cuda.synchronize()
        graphs[phase] = graph
        keep.append(outputs)
        symbols[phase] = graph_kernels(graph)
        names = ("dq", "dk", "dv", "dsink") if mode == "supplied" else ("dq", "dk", "dv")
        targets = expected[1:]
        if phase == "training":
            names, targets = ("o", *names), expected
        values[phase], oracle_errors[phase] = {}, {}
        for name, tensor, ref in zip(names, outputs, targets, strict=True):
            oracle_errors[phase][name] = metrics(tensor, ref)
            # Full-tensor oracle checks stay on the GPU. At most 512 evenly
            # spaced elements per tensor cross the process boundary.
            flat = tensor.detach().reshape(-1)
            count = min(512, flat.numel())
            indices = torch.arange(count, device=flat.device) * (flat.numel() - 1) // max(1, count - 1)
            values[phase][name] = flat[indices].cpu()
    return graphs, keep, (digest.hexdigest(), symbols, oracle_errors, values)


def worker(root, pipe):
    try:
        import torch

        # Load only RTX from the supplied tree; both workers use the interpreter's
        # same Torch/CuTe stack even when a root is a complete site-packages.
        spec = importlib.util.spec_from_file_location("rtx", root / "rtx/__init__.py")
        rtx = importlib.util.module_from_spec(spec)
        sys.modules["rtx"] = rtx
        spec.loader.exec_module(rtx)
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("highest")
        pipe.send(dict(rtx=rtx.__file__, rtx_py_sha256=source_digest(root, "rtx"),
                       torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                       visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")))
        while True:
            cmd, *args = pipe.recv()
            if cmd == "stop":
                break
            if cmd == "release":
                graphs = keep = None
                graph = None
                torch.cuda.empty_cache()
                pipe.send(True)
                continue
            if cmd == "case":
                graphs, keep, payload = prepare(rtx.flash_attention, *args)
                torch.cuda.empty_cache()
                pipe.send(payload)
                del payload
                continue
            phase, reps = args
            graph = graphs[phase]
            for _ in range(4):
                graph.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(reps):
                graph.replay()
            end.record()
            end.synchronize()
            pipe.send(start.elapsed_time(end) * 1000 / reps)
    except Exception:
        pipe.send({"error": traceback.format_exc()})
    finally:
        pipe.close()


def compare(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"Different output contracts: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
    diff = (a.float() - b.float()).abs()
    norm, peak = a.float().norm().item(), a.float().abs().max().item()
    err, max_abs = diff.norm().item(), diff.max().item()
    finite = all(math.isfinite(x) for x in (norm, peak, err, max_abs))
    return dict(relative_l2=err / norm if finite and norm else (0.0 if err == 0 else None),
                max_abs=max_abs if finite else None,
                passed=finite and err <= 0.025 * norm + 2e-5 and max_abs <= 0.06 * peak + 2e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="root containing baseline rtx/__init__.py")
    parser.add_argument("--candidate", required=True, type=Path, help="root containing candidate rtx/__init__.py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--suite", choices=SUITES, default="historical")
    parser.add_argument("--cases", nargs="+", choices=CASES, help="override the suite with explicit cases")
    parser.add_argument("--modes", "--sink-modes", nargs="+", choices=("fixed", "supplied"), default=None)
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--replays", type=int, default=40)
    args = parser.parse_args()
    keys = args.cases or SUITES[args.suite]
    modes = args.modes or (["fixed", "supplied"] if args.suite == "sink16" else ["supplied"])
    if any(len(v) != len(set(v)) for v in (keys, modes, args.phases)):
        parser.error("case, mode and phase names must be distinct")
    if min(args.replays, args.pairs) < 1:
        parser.error("--pairs and --replays must be positive")
    import torch

    torch.set_num_threads(1)
    ctx = multiprocessing.get_context("spawn")
    workers = {}
    report = dict(command=[sys.executable, *sys.argv], pairs=args.pairs, replays=args.replays,
                  suite=args.suite, modes=modes, phases=args.phases, environment={}, cases={})
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(args.output)

    def receive(arm):
        data = workers[arm][1].recv()
        if isinstance(data, dict) and "error" in data:
            raise RuntimeError(f"{arm}: {data['error']}")
        return data

    def request(arm, *cmd):
        workers[arm][1].send(cmd)
        return receive(arm)

    try:
        for arm in ARMS:
            root = getattr(args, arm).resolve()
            if not (root / "rtx/__init__.py").is_file():
                parser.error(f"{root} must contain rtx/__init__.py")
            pipe, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(root, child))
            proc.start()
            child.close()
            workers[arm] = (proc, pipe)
            report["environment"][arm] = receive(arm)
        for key, mode in ((k, m) for k in keys for m in modes):
            case = CASES[key]
            if key in HISTORICAL_CASES:
                seed = 891 + 2 * list(HISTORICAL_CASES).index(key)
            else:
                seed = 1234 + list(ATTENTION_CASES).index(key)
            label = key if modes == ["supplied"] else f"{key}_{mode}"
            row = report["cases"][label] = dict(shape=asdict(case), case=key, mode=mode, seed=seed,
                cuda_kernel_symbols={}, fp32_oracle={}, phases={},
                agreement_scope="up to 512 evenly spaced elements per tensor")
            results, hashes = {}, {}
            for arm in ARMS:
                print(label, "preparing", arm, flush=True)
                hashes[arm], row["cuda_kernel_symbols"][arm], row["fp32_oracle"][arm], results[arm] = request(
                    arm, "case", key, seed, mode, args.phases)
                if not all(m["passed"] for phase in row["fp32_oracle"][arm].values() for m in phase.values()):
                    raise ValueError(f"{arm} {label} exceeded the FP32 oracle gates")
            if hashes["baseline"] != hashes["candidate"]:
                raise ValueError(f"Input hashes differ: {hashes}")
            row["inputs_sha256"] = hashes["baseline"]
            row["agreement"] = {
                phase: {name: compare(t, results["candidate"][phase][name])
                        for name, t in results["baseline"][phase].items()} for phase in args.phases
            }
            if not all(v["passed"] for phase in row["agreement"].values() for v in phase.values()):
                raise ValueError(f"{key} exceeded the BF16 comparison gates")
            del results
            for phase in args.phases:
                samples = {arm: [] for arm in ARMS}
                order = []
                for pair in range(args.pairs):
                    first = ARMS if pair % 2 == 0 else ARMS[::-1]
                    for seq in (first, first[::-1]):
                        order.append(seq)
                        for arm in seq:
                            samples[arm].append(request(arm, "time", phase, args.replays))
                ratios = [b / c for b, c in zip(samples["baseline"], samples["candidate"], strict=True)]
                row["phases"][phase] = dict(order=order, samples_us=samples,
                    median_us={a: statistics.median(t) for a, t in samples.items()},
                    paired_baseline_over_candidate=ratios, median_speedup=statistics.median(ratios))
                save()
                print(label, phase, row["phases"][phase]["median_us"], flush=True)
            for arm in ARMS:
                request(arm, "release")
        report["complete"] = True
        save()
    except Exception:
        report["error"] = traceback.format_exc()
        save()
        raise
    finally:
        for proc, pipe in workers.values():
            try:
                pipe.send(("stop",))
            except (BrokenPipeError, ConnectionResetError):
                pass
            pipe.close()
        for proc, _ in workers.values():
            proc.join()


if __name__ == "__main__":
    main()
