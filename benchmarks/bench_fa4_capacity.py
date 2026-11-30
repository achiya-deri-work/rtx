"""Qualify ordinary RTX BF16 attention against a clock-matched dense MMA throughput ceiling."""
import argparse
import ctypes
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import uuid

if __package__:
    from .bench_rtx_fa4 import CASES, PHASES, SUITES, backend_api, prepare
    from .score_fa4_release import CAPACITY_FLOOR, CAPACITY_PROTOCOL, useful_bf16_flops
else:
    from bench_rtx_fa4 import CASES, PHASES, SUITES, backend_api, prepare
    from score_fa4_release import CAPACITY_FLOOR, CAPACITY_PROTOCOL, useful_bf16_flops

CLOCK_METHOD = "matched-sm-clock64-globaltimer-v1"
# Collect a disjoint result for each CTA. Physical SM IDs on a harvested device
# need not be consecutive. The host matches IDs across the two boundaries.
CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void stamp(uint64_t *rows) {
    if (threadIdx.x != 0) return;
    unsigned sm;
    uint64_t ns, cycles;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(cycles));
    rows[3 * blockIdx.x] = sm;
    rows[3 * blockIdx.x + 1] = cycles;
    rows[3 * blockIdx.x + 2] = ns;
}
__global__ void dense_mma(float *sink, unsigned a, unsigned b) {
    float c[8][4] = {};
    #pragma unroll 1
    for (int r = 0; r < 1024; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3])
                : "r"(a),"r"(a),"r"(a),"r"(a),"r"(b),"r"(b));
        }
    }
    float sum = 0.f;
    #pragma unroll
    for (int i=0;i<8;++i) for (int j=0;j<4;++j) sum += c[i][j];
    sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
extern "C" int launch_stamp(uint64_t *p, int n, cudaStream_t stream) {
    stamp<<<n,32,0,stream>>>(p);
    return (int)cudaGetLastError();
}
extern "C" int launch_mma(float *p, int n, cudaStream_t stream) {
    dense_mma<<<n,256,0,stream>>>(p,0x3c003c00,0x3c003c00);
    return (int)cudaGetLastError();
}
"""


class DeviceClock:
    def __init__(self, directory, sms):
        import torch

        src = directory / "capacity.cu"
        so = directory / "capacity.so"
        src.write_text(CUDA_SOURCE)
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("nvcc must be available for the SM120 calibration")
        subprocess.run([nvcc, "-O3", "-arch=sm_120a", "--shared", "-Xcompiler=-fPIC",
                        str(src), "-o", str(so)], check=True)
        self.lib = ctypes.CDLL(str(so))
        for op in (self.lib.launch_stamp, self.lib.launch_mma):
            op.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            op.restype = ctypes.c_int
        self.sms = sms
        self.blocks = sms * 8
        self.start = torch.empty((self.blocks, 3), device="cuda", dtype=torch.int64)
        self.stop = torch.empty_like(self.start)
        self.sink = torch.empty(self.blocks * 256, device="cuda")
        self.stream = torch.cuda.current_stream().cuda_stream
        self.begin_event, self.end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.begin_event.record()
        self.end_event.record()
        self.end_event.synchronize()

    def launch(self, op, tensor):
        status = op(tensor.data_ptr(), self.blocks, self.stream)
        if status:
            raise RuntimeError(f"Calibration CUDA launch returned {status}")

    def mma(self):
        self.launch(self.lib.launch_mma, self.sink)

    def measure(self, replay, repeats):
        self.launch(self.lib.launch_stamp, self.start)
        self.begin_event.record()
        for _ in range(repeats):
            replay()
        self.end_event.record()
        self.launch(self.lib.launch_stamp, self.stop)
        # The copies synchronize once all replay and boundary kernels have finished.
        before = {}
        for sm, cycles, ns in self.start.cpu().tolist():
            if sm not in before or ns > before[sm][1]:
                before[sm] = (cycles, ns)
        after = {}
        for sm, cycles, ns in self.stop.cpu().tolist():
            if sm not in after or ns < after[sm][1]:
                after[sm] = (cycles, ns)
        if len(before) != self.sms or before.keys() != after.keys():
            raise RuntimeError(f"Incomplete SM coverage {sorted(before)} / {sorted(after)}")
        elapsed_ms = self.begin_event.elapsed_time(self.end_event)
        bounds = [[sm, before[sm][0], after[sm][0], before[sm][1], after[sm][1]] for sm in sorted(before)]
        deltas = [end - begin for _, begin, end, _, _ in bounds]
        spans = [(t1 - t0) / 1e6 for _, _, _, t0, t1 in bounds]
        if min(deltas) <= 0 or any(abs(s - elapsed_ms) > max(0.100, elapsed_ms * .02) for s in spans):
            raise RuntimeError(f"SM interval does not match CUDA-event block: {elapsed_ms} ms, {min(spans)}–{max(spans)} ms")
        # A per-SM counter integrates the changing clock. Its arithmetic mean
        # times the number of SMs is the actual chip-wide cycle opportunity.
        return dict(clock_valid=True, clock_method=CLOCK_METHOD, sm_count=self.sms, elapsed_ms=elapsed_ms,
                    sm_cycles=statistics.mean(deltas), replays=repeats, sm_clock_bounds=bounds)


def calibrate(clock, gpu_uuid):
    import torch

    # Several hundred ms of register-only work brings clocks out of the idle state.
    for _ in range(256):
        clock.mma()
    torch.cuda.synchronize()
    samples = []
    for _ in range(8):
        sample = clock.measure(clock.mma, 128)
        sample["flops"] = sample["replays"] * clock.blocks * (256 // 32) * 1024 * 8 * (2 * 16 * 8 * 16)
        samples.append(sample)
    rates = [row["flops"] / (clock.sms * row["sm_cycles"]) for row in samples]
    if min(rates) < .95 * max(rates):
        raise RuntimeError(f"Unstable dense MMA calibration {rates}")
    return dict(kind="dense-bf16-fp32-mma", gpu_uuid=gpu_uuid, sms=clock.sms, samples=samples,
                blocks=clock.blocks, threads_per_block=256, iterations=1024, mma_per_iteration=8,
                method="SM120 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32; 8 independent register accumulators",
                cuda_source_sha256=hashlib.sha256(CUDA_SOURCE.encode()).hexdigest(),
                ops_per_sm_cycle=max(rates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtx-source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", choices=CASES, nargs="+",
                        default=["dense_gqa128_long", *SUITES["packed16"]])
    parser.add_argument("--phase", choices=PHASES, help="capture and measure a single phase (default: both)")
    parser.add_argument("--order-seed", type=int, default=41)
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--min-block-ms", type=float, default=100.)
    args = parser.parse_args()
    selected = (args.phase,) if args.phase else PHASES
    if args.replays <= 0 or not math.isfinite(args.min_block_ms) or args.min_block_ms <= 0:
        parser.error("positive replays and minimum block duration required")
    import torch

    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) != (12, 0):
        parser.error("the calibration targets SM120")
    args.rtx_source = args.rtx_source.resolve()
    api, env = backend_api("rtx", args)
    versions = {name: importlib.metadata.version(name) for name in
                ("nvidia-cutlass-dsl", "quack-kernels", "triton", "cuda-bindings")}
    device_uuid = str(props.uuid)
    env.update(torch=torch.__version__, cuda=torch.version.cuda, device=props.name, gpu_uuid=device_uuid,
               capability=[props.major, props.minor], sms=props.multi_processor_count,
               visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), versions=versions)
    result = dict(command=[sys.executable, *sys.argv], timing_protocol=CAPACITY_PROTOCOL, run_id=uuid.uuid4().hex,
                  order_seed=args.order_seed, replays=args.replays, seed=1234, pairs=3,
                  environment={"rtx": env}, phases=list(selected), complete=False, cases={})
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        tmp.replace(args.output)

    with tempfile.TemporaryDirectory(prefix="rtx-fa4-capacity-") as tmp:
        clock = DeviceClock(Path(tmp), props.multi_processor_count)
        result["calibration"] = calibrate(clock, device_uuid)
        save()
        rng = random.Random(args.order_seed)
        for name in args.cases:
            case = CASES[name]
            seed = 1234 + list(CASES).index(name)
            graphs, keep, setup = prepare("rtx", api, case, seed, phases=selected)
            phases = {}
            for phase in selected:
                pilot = clock.measure(graphs[phase].replay, 8)
                ms = pilot["elapsed_ms"] / pilot["replays"]
                repeats = max(args.replays, math.ceil(args.min_block_ms / ms))
                phases[phase] = dict(useful_flops=useful_bf16_flops(case, phase), samples=[],
                                     replays=repeats, warmup_replays=max(4, math.ceil(20 / ms)))
            for _ in range(6):
                order = list(selected)
                rng.shuffle(order)
                for phase in order:
                    replay = graphs[phase].replay
                    data = phases[phase]
                    for _ in range(data["warmup_replays"]):
                        replay()
                    data["samples"].append(clock.measure(replay, data["replays"]))
            result["cases"][name] = dict(shape=asdict(case), seed=seed, setup={"rtx": setup}, phases=phases)
            save()
            throughput = max(CAPACITY_FLOOR, result["calibration"]["ops_per_sm_cycle"])
            fractions = {}
            for phase, data in phases.items():
                fractions[phase] = statistics.median(
                    data["useful_flops"] * sample["replays"] / (sample["sm_cycles"] * clock.sms * throughput)
                    for sample in data["samples"]
                )
            print(name, {phase: round(value, 4) for phase, value in fractions.items()}, flush=True)
            del replay, graphs, keep
            torch.cuda.empty_cache()
    result["complete"] = True
    save()


if __name__ == "__main__":
    main()
