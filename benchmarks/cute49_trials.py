"""CuTe 4.9 SM120 experiments. Run via python -m benchmarks.cute49_trials."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import cutlass
import torch
from cutlass import Int32, cute

from rtx.kernels import mx_attention_cute as att
from rtx.kernels import mxfp8_saved as saved
from rtx.kernels.mxfp8_saved_dw import Reblock, scale_groups
from rtx.kernels.mxfp8_warp_reblock import WarpReblock

ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def signature(*tensors):
    return hashlib.sha256(
        b"".join(
            x.contiguous().view(torch.uint8).cpu().numpy().tobytes() for x in tensors
        )
    ).hexdigest()


def pack(tokens, d, heads=8, warps=8, rope=True):
    # Strided K branch of a fused QKV projection, with fit enabled.
    lengths = [2048] * (tokens // 2048)
    if tokens % 2048:
        lengths.extend([33, 0, tokens % 2048 - 33])
    buf = torch.randn(tokens, 3, heads, d, device="cuda", dtype=torch.bfloat16)
    src = buf[:, 1].as_strided(((tokens - 1) * 3 * heads * d + heads * d,), (1,))
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    data = torch.empty((tokens, heads, d), dtype=torch.uint8, device="cuda")
    codes = data.new_empty((tokens, heads, d // 32))
    gain = torch.empty((tokens, heads), device="cuda", dtype=torch.float16)
    args = [cu, data.flatten(), codes.flatten()]
    outputs = [data, codes, gain]
    if rope:
        w = torch.randn(d, device="cuda")
        x = torch.randn(tokens * (d // 2), device="cuda")
        rstd = w.new_empty((tokens * heads,))
        args.extend([w, x.sin(), x.cos(), rstd])
        outputs.append(rstd)
    args.append(gain.flatten())
    op = att.Pack(heads, d, heads * 3 * d, warps, True, rope)
    return op, (src, tuple(args), tokens, max(lengths), len(lengths)), outputs


def activation(tokens, h, backward):
    x = (
        (torch.randn(tokens, 2 * h, device="cuda") * 32)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .flatten()
    )
    scales = torch.randint(
        119, 128, (tokens * h // 16,), device="cuda", dtype=torch.uint8
    )
    out = torch.empty_like(x, dtype=torch.bfloat16)
    if backward:
        grad = torch.randn(tokens * h, device="cuda", dtype=torch.bfloat16)
        return (
            saved.VectorSiLU(True, True, False, 128, False),
            (x, (grad, out, scales), tokens, h),
            [out],
        )
    return saved.Unpack(), (x, (scales, out), tokens, 2 * h), [out]


def reblock(m, h, o, e, native):
    capacity = (m + 127) // 128 * 128 if native else m
    p = (
        (torch.randn(e * m * h, device="cuda") * 32)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    s = torch.randint(119, 128, (e * m * h // 32,), device="cuda", dtype=torch.uint8)
    b = p.new_empty(e * capacity * h)
    sb = p.new_empty(e * capacity * h // 32)
    op = Reblock(native, o, e, groups=scale_groups(capacity))
    if not o:
        return op, (p, (s, b, sb), m, h), [b, sb]
    dy = torch.randn(m * o, device="cuda", dtype=torch.bfloat16)
    a, sa = p.new_empty(capacity * o), p.new_empty(capacity * o // 32)
    return op, (dy, (p, s, a, b, sa, sb), m, h), [a, b, sa, sb]


def build(op, inputs, mode):
    from dataclasses import replace

    if mode in ("decode", "both"):
        op = replace(op, bf16_decode=True)
    if mode in ("encode", "both"):
        op = replace(op, native_encode=True)
    if mode.startswith("warp"):
        op = WarpReblock(op.native, op.outputs, op.experts, int(mode[4]))
    options = (
        att.Compiler().options()
        if isinstance(op, att.Pack)
        else "--enable-tvm-ffi --opt-level 3"
    )
    compiler = cute.compile
    if mode == "legacy":
        compiler = cute.compile[cute.DisableCuteExtCompile]
    if mode == "python":
        options += " --divmod-semantics=python"

    def spec(x):
        ty = att._DTYPES[x.dtype]
        return cute.runtime.make_fake_tensor(
            ty, (cute.sym_int(),), stride=(1,), assumed_align=ty.width // 8
        )

    src, args, *nums = inputs
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    fn = compiler(
        op,
        spec(src),
        tuple(map(spec, args)),
        *(Int32(1) for n in nums),
        stream,
        options=options,
    )
    return lambda: fn(*inputs)


def graph(run):
    for _ in range(4):
        run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(8):
            run()
    g.replay()
    torch.cuda.synchronize()
    return g


def observe():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=clocks.sm,power.draw,memory.used,temperature.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def sample(g, reps):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(4):
        g.replay()
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (8 * reps)


def measure(runs, reps, quick):
    # Each B position runs every alternative once. Reverse each successive group.
    groups = []
    for i, order in enumerate(ORDERS[:1] if quick else ORDERS):
        if i:
            time.sleep(4)
        data = {k: [] for k in runs}
        others = list(runs)[1:][:: (-1 if i % 2 else 1)]
        before = observe()
        for slot in order:
            for name in ["base"] if slot == "A" else others:
                data[name].append(sample(runs[name], reps))
        groups.append(
            {"order": order, "before": before, "after": observe(), "us": data}
        )
    med = statistics.median
    times = {k: med(x for g in groups for x in g["us"][k]) for k in runs}
    ratios = {k: [med(g["us"]["base"]) / med(g["us"][k]) for g in groups] for k in runs}
    return {
        "groups": groups,
        "median_us": times,
        "speedup": {k: med(v) for k, v in ratios.items()},
        "ratios": ratios,
        "replays": reps,
    }


def trial(case, quick):
    op, inputs, outputs = case
    modes = ["base", "decode", "legacy", "python"]
    if isinstance(op, att.Pack):
        modes.extend(["encode", "both"])
    if isinstance(op, Reblock):
        modes = ["base", "warp4w", "warp8w"]
    record = {"op": repr(op), "shape": inputs[2:], "compile_s": {}}
    graphs, owners = {}, []
    for mode in modes:
        start = time.monotonic()
        fn = build(op, inputs, mode)
        owners.append(fn)
        record["compile_s"][mode] = time.monotonic() - start
        for t in outputs:
            t.fill_(17 if mode == "base" else 19)
        g = graph(fn)
        digest = signature(*outputs)
        if mode == "base":
            record["digest"] = digest
        if digest != record["digest"]:
            raise AssertionError((mode, digest, record["digest"]))
        graphs[mode] = g
    record.update(
        measure(graphs, min(64, max(3, int(500 / sample(graphs["base"], 10)))), quick)
    )
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["pack", "saved", "reblock"])
    ap.add_argument("output", type=Path)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(123)
    record = {
        "torch": str(torch.__version__),
        "cute": cutlass.__version__,
        "gpu": torch.cuda.get_device_name(),
        "cases": {},
        "quick": args.quick,
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.family == "reblock":
            for shape in [
                (160, 384, 256, 1, False),
                (512, 768, 384, 1, True),
                (2048, 2048, 768, 1, True),
                (8192, 4096, 1536, 1, True),
                (16384, 2048, 768, 1, True),
                (8192, 4096, 1536, 1, False),
                (352, 128, 0, 36, False),
                (1536, 384, 0, 32, False),
            ]:
                result = trial(reblock(*shape), args.quick)
                name = "-".join(map(str, shape))
                print(name, result["speedup"], flush=True)
                record["cases"][name] = result
                args.output.write_text(
                    json.dumps(record, allow_nan=False, indent=2) + "\n"
                )
            return
        for n in (2048, 16481):
            for width in (64, 128) if args.family == "pack" else (384, 2048):
                for flag in (True, False):
                    name = f"{args.family}-{n}-{width}-{flag}"
                    case = (
                        pack(n, width, rope=flag)
                        if args.family == "pack"
                        else activation(n, width, flag)
                    )
                    result = trial(case, args.quick)
                    record["cases"][name] = result
                    print(name, result["speedup"], flush=True)
                    args.output.write_text(
                        json.dumps(record, allow_nan=False, indent=2) + "\n"
                    )
                    del case


if __name__ == "__main__":
    main()
