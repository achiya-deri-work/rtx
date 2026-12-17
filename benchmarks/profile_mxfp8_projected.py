"""Time stages inside the existing projected MXFP8 graph with external CUDA events.

A is the unmodified graph. B repeats the same inputs and recipe with markers.
Run one case per process. No device-wide profiling or counter collection.
"""
import argparse
import json
import statistics
import time
from contextlib import ExitStack
from unittest.mock import patch

import torch
import triton

import rtx._qk_mxfp8_attention as attention
import rtx._qk_mxfp8_pv as pv
import rtx._qk_mxfp8_square as square
import rtx.kernels.qk_mxfp8_projection as projection
from bench_qk_mxfp8_projected_dp import WORKLOADS, errors, measure
from rtx.autotune.mxfp8_attention import ORDERS, summarize
from bench_mxfp8_encoder import cases as encoder_cases


RECIPES = {
    "uniform_mha128": "mx_square_decoded@2",
    "uniform_4k_mha128": "mx_square_decoded@1",
    "uniform_8k_mha128": "mx_square_decoded@3",
    "ragged_gqa64": "mx_square_decoded_compact@1",
}


for label, workload in encoder_cases().items():
    for schedule in (6, 7):
        name = f"encoder_{label}_{schedule}"
        WORKLOADS[name] = workload
        RECIPES[name] = f"mx_square_decoded@{schedule}"


def marked_graph(capture):
    events = {}

    def mark(name):
        if torch.cuda.is_current_stream_capturing():
            if name in events:
                raise RuntimeError(f"duplicate marker {name}")
            events[name] = torch.cuda.Event(enable_timing=True, external=True)
            events[name].record()

    with ExitStack() as stack:
        def wrap(module, attr, after, before=None):
            original = getattr(module, attr)

            def call(*args, **kwargs):
                if before:
                    mark(before)
                value = original(*args, **kwargs)
                mark(after)
                return value

            stack.enter_context(patch.object(module, attr, call))

        # Record just around the main Triton launch inside the registered op.
        original_wrap = attention.wrap_triton

        class Launch:
            def __getitem__(self, grid):
                launch = original_wrap(attention.packed_backward)[grid]

                def call(*args, **kwargs):
                    mark("zero_scratch")
                    value = launch(*args, **kwargs)
                    mark("attention_bwd")
                    return value
                return call

        def instrument(kernel):
            return Launch() if kernel is attention.packed_backward else original_wrap(kernel)

        stack.enter_context(patch.object(attention, "wrap_triton", instrument))
        wrap(square, "square_prologue", "prologue", "start")
        wrap(pv, "pack_mx_pv_value", "pack_v")
        wrap(pv, "mx_pv_forward", "attention_fwd")
        wrap(torch.nn.functional, "linear", "projection")
        wrap(projection, "packed_output_projection_dgrad_delta", "projection_do_delta")
        wrap(projection, "dgrad_zero_dq", "projection_do_delta")
        wrap(attention, "_packed_backward_op", "finish_grads", "projection_dw")
        wrap(torch.autograd, "grad", "prologue_bwd")
        graph, outputs = capture()
    if len(events) != 11:
        raise RuntimeError(f"incomplete graph markers {list(events)}")
    return graph, outputs, events


def profile(name, step):
    case, arm = WORKLOADS[name], RECIPES[name]
    free = []

    def guard():
        free.append(torch.cuda.mem_get_info()[0] >> 20)
        if free[-1] < 6144:
            raise RuntimeError("insufficient free memory")

    def capture():
        step(arm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = step(arm)
        graph.replay()
        return graph, outputs

    guard()
    control, reference = capture()
    marked, actual, events = marked_graph(capture)
    delta = errors(actual, reference)
    if max(delta.values()) > .001:
        raise RuntimeError(f"changed gradients {delta}")
    torch.cuda.synchronize()
    graphs = {"A": control, "B": marked}
    blocks, samples, pauses = [], [], []
    for order in ORDERS:
        if blocks:
            start = time.monotonic()
            time.sleep(4)
            pauses.append(time.monotonic() - start)
        guard()
        times = {"A": [], "B": []}
        for letter in order:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[letter].replay()
            stop.record()
            stop.synchronize()
            times[letter].append(1000 * start.elapsed_time(stop))
            if letter == "B":
                samples.append({
                    key: 1000 * a.elapsed_time(b)
                    for a, (key, b) in zip(events.values(), list(events.items())[1:])
                })
        blocks.append(times)
    medians = {key: statistics.median(row[key] for row in samples) for key in samples[0]}
    return dict(case=name, arm=arm, lengths=case.q_lengths, heads=case.hq, kv_heads=case.hkv,
                width=case.d, seed=1472, torch=str(torch.__version__), triton=triton.__version__,
                gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() >> 20,
                free_mib=free, relative_l2=delta, pauses_s=pauses, timing=summarize(blocks),
                phase_median_us=medians, phases_us=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=RECIPES)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.10)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = measure(WORKLOADS[args.case], (RECIPES[args.case],),
                         profile=lambda step: profile(args.case, step))
        print(json.dumps(result, allow_nan=False))
