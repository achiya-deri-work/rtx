"""Replay the 12 packed Edu expert updates on synthetic gradients with CUDA graphs."""

import json
import statistics
import time
from dataclasses import replace

import torch

from rtx.kernels.expert_gram_sym import SymGram
from rtx.optim import _muon_schedule as schedule
from rtx.optim._publication import Group


def expert_banks():
    torch.manual_seed(412)
    entries = []
    for shape in [(100, 512, 1024), (100, 1024, 256)] * 12:
        p = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        master = torch.empty_like(p, dtype=torch.float32).normal_(std=0.02)
        entries.append((p, master))
    group = Group(entries, True)
    for i, (p, writer) in enumerate(group.writers):
        p.grad = torch.empty_like(p).normal_(std=0.001)
        writer.m = torch.empty_like(writer.master).normal_(std=0.00035)
        writer.gram = SymGram(
            rows=256,
            width=1024,
            bf16=True,
            tall=bool(i % 2),
            stages=3,
            single_barrier=True,
            k_step=32 if i % 2 else 64,
        )
    return group


def benchmark():
    group = expert_banks()
    prior = schedule.Schedule(chunk=2, split=True, stages=4, poly_stages=3)
    arms = {
        "A": prior,
        "B": replace(prior, stream_grad=True, vector_apply=True),
        "C": replace(prior, stream_grad=True),
        "D": replace(prior, vector_apply=True),
    }
    plans = (schedule.Schedule(), *arms.values())
    if not set(plans).issubset(schedule.options(group)):
        raise RuntimeError("Expected the E100 Muon schedules")
    # Check outputs against the serial reference on restored private banks.
    times, rejected, _ = schedule._bank_trials(group, plans, len(plans), float("inf"))
    if rejected or len(times) != len(plans):
        raise RuntimeError(f"Muon equivalence check failed for {rejected}")
    worker = torch.cuda.Stream()
    clip = group.outer.new_tensor([0.82])
    rates = group.outer.new_tensor([0.999997, -0.00002])
    graphs = {
        k: schedule._capture(group, plan, worker, clip, rates)
        for k, plan in arms.items()
    }
    # Timing only. The shared state advances between these graph replays.
    for k in "ABCD" * 3:
        graphs[k].replay()
    samples = {k: [] for k in arms}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        torch.cuda.synchronize()
        if i:
            time.sleep(4)
        for k in ("CDDC" if i % 2 else "DCCD") + order:
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            samples[k].append(start.elapsed_time(end))
    return {
        "device": torch.cuda.get_device_name(),
        "arms": {k: repr(plan) for k, plan in arms.items()},
        "milliseconds": samples,
        "medians": {k: statistics.median(v) for k, v in samples.items()},
    }


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(benchmark(), indent=2))
