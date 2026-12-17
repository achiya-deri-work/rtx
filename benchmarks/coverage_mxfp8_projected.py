"""Matched B16 causal training at additional lengths, with shared idle gaps."""
import argparse
import json
import time
from pathlib import Path

import torch
import triton

from bench_qk_mxfp8_projected_dp import backend_api, errors, measure
from bench_rtx_fa4 import Case, PACKED_LENGTHS
from rtx.autotune.mxfp8_attention import ORDERS, summarize


# The next two distributions match B16 x 1024 in total tokens.
MIXED = tuple(t for x in (512, 577, 641, 703, 769, 831, 895, 961) for t in (x, 2048 - x))
SKEWED = tuple(t for x in (1, 31, 32, 33, 63, 64, 65, 127) for t in (x, 2048 - x))
LENGTHS = {
    "512": (512,) * 16,
    "1024": (1024,) * 16,
    "2048": (2048,) * 16,
    "mixed": MIXED,
    "skew": SKEWED,
    "ragged2k": PACKED_LENGTHS["2k"],
}
CASES = {
    f"{layout}_{label}": Case(True, lengths, lengths, 8, hk, d, True)
    for layout, hk, d in (("mha128", 8, 128), ("gqa64", 2, 64))
    for label, lengths in LENGTHS.items()
}


def recipes(case):
    compact = case.hkv < case.hq
    recipe = "mx_square_decoded_compact" if compact else "mx_square_decoded"
    # Keep three stages on uniform 1K MHA, matching the previous 1K control.
    baseline = 2 if not compact and case.q_lengths == (1024,) * 16 else 1
    return f"{recipe}@{baseline}", f"{recipe}@6"


def differences(actual, reference):
    # Four live graphs leave little room for full-size FP32 validation buffers.
    if max(t.numel() for t in reference.values()) <= 24 * 2**20:
        delta = errors(actual, reference)
        absolute = {k: (actual[k].float() - ref.float()).abs().max().item()
                    for k, ref in reference.items()}
        return delta, absolute

    delta, absolute = {}, {}
    for key, ref in reference.items():
        x, y = actual[key], ref
        if x.shape != y.shape:
            raise ValueError(f"shape mismatch for {key}")
        chunks = []
        for a, b in zip(x.split(2048), y.split(2048), strict=True):
            diff = a.float() - b.float()
            chunks.append(torch.stack([diff.norm(), b.float().norm(), diff.abs().max()]))
        parts = torch.stack(chunks)
        if not parts.isfinite().all():
            raise RuntimeError(f"Nonfinite {key}")
        delta[key] = (parts[:, 0].norm() / parts[:, 1].norm().clamp_min(1e-12)).item()
        absolute[key] = parts[:, 2].max().item()
    return delta, absolute


def time_pairs(graphs, candidate, controls, guard):
    """Each pair completes an eight-letter block before the next pair begins."""
    blocks = {name: [] for name in controls}
    pauses = []
    for i, order in enumerate(ORDERS):
        if i:
            start = time.monotonic()
            time.sleep(4)
            pauses.append(time.monotonic() - start)
        guard()
        # Each comparison is first twice or last twice, or always in the middle.
        for name in (controls if i in (0, 3) else reversed(controls)):
            samples = {"A": [], "B": []}
            for letter in order:
                graph = graphs[name if letter == "A" else candidate]
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples[letter].append(1000 * start.elapsed_time(end))
            blocks[name].append(samples)
    return {name: summarize(values) for name, values in blocks.items()}, pauses


def run(args, *, case=None, arms=None, reserve_mib=6144):
    case = CASES[args.case] if case is None else case
    prior, candidate = recipes(case) if arms is None else arms
    controls = [prior, "fa2", "fa4"]
    history = []

    def guard():
        free = torch.cuda.mem_get_info()[0] >> 20
        history.append(dict(free_mib=free, allocated_mib=torch.cuda.memory_allocated() >> 20,
                            reserved_mib=torch.cuda.memory_reserved() >> 20))
        if free < reserve_mib:
            raise RuntimeError(f"less than {reserve_mib} MiB free")

    guard()
    backends, sources = {}, {}
    for name in ("fa2", "fa4"):
        backends[name], sources[name] = backend_api(name, args)

    def paired(graphs, outputs):
        checks = {}
        for name in controls:
            delta, absolute = differences(outputs[candidate], outputs[name])
            if name == prior and max(delta.values()) > .001:
                raise RuntimeError(f"schedule changed gradients {delta}")
            checks[name] = dict(relative_l2=delta, max_abs=absolute)
        torch.cuda.synchronize()
        timing, pauses = time_pairs(graphs, candidate, controls, guard)
        return dict(results={k: dict(timing[k], **checks[k]) for k in controls}, pauses_s=pauses)

    with torch.cuda.stream(torch.cuda.Stream()):
        result = measure(case, [*controls, candidate], backends, paired=paired)
    return dict(case=args.case, lengths=case.q_lengths, heads=case.hq, kv_heads=case.hkv, width=case.d,
                tokens=sum(case.q_lengths),
                pairs=sum(n * (n + 1) // 2 if case.causal else n * n for n in case.q_lengths),
                candidate=candidate, controls=controls, seed=1472, torch=str(torch.__version__),
                triton=triton.__version__, gpu=torch.cuda.get_device_name(), sources=sources, history=history,
                peak_mib=torch.cuda.max_memory_allocated() >> 20, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--fa4-source", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.10)
    print(json.dumps(run(args), allow_nan=False))
