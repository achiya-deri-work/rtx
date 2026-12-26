"""Paired replay of six routed E32 layers with three normalization implementations."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

from . import train_situ_muon_rms as study

adam, exact = study.adam, study.exact
PAIRS = (
    ("nv_shape", "nv_cute"),
    ("mx_shape", "mx_cute"),
    ("nv_split", "nv_cute"),
    ("mx_split", "mx_cute"),
    ("nv_staged", "nv_cute"),
    ("mx_cute", "nv_cute"),
)
STEPS = 3
WARMUP = 2
PHASES = ("forward", "backward", "optimizer", "joint")


def observe():
    index = os.environ["CUDA_VISIBLE_DEVICES"]
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            index,
            "--query-gpu=uuid,clocks.sm,memory.used,power.draw,temperature.gpu,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def build(arms):
    groups = {}
    keep = []
    memory = {}
    for label, key in (("nv", "selected"), ("mx", "mx")):
        groups[label + "_shape"] = arms[key]
        for mode in ("split", "staged", "cute") if label == "nv" else ("split", "cute"):
            name = label + "_" + mode
            group = []
            torch.cuda.synchronize()
            before = torch.cuda.memory_reserved()
            for work, arm in arms[key]:
                if mode == "split":
                    alt, rates = exact.bind(arm, True)
                else:
                    alt, rates = study.kernel.bind(arm, fused=mode == "cute")
                group.append((work, alt))
                keep.append(rates)
            groups[name] = group
            torch.cuda.synchronize()
            memory[name] = torch.cuda.memory_reserved() - before
    return groups, keep, memory


@torch.no_grad()
def restore(group):
    torch.cuda.manual_seed(733)
    for work, arm in group:
        arm.opt.restore(work[0][1:3])


def validate(groups):
    records = {}
    for name, group in groups.items():
        restore(group)
        for _ in range(STEPS):
            for _, arm in group:
                arm.replay()
        for _, arm in group:
            adam.base.valid(arm)
            assert arm.opt.step.item() == STEPS
        records[name] = adam.job.digest(
            t for _, arm in group for t in (*arm.values, arm.norm)
        )
    assert records["nv_split"] == records["nv_staged"] == records["nv_cute"]
    assert records["mx_split"] == records["mx_cute"]
    for p in ("nv", "mx"):
        assert records[p + "_shape"] != records[p + "_cute"]
    return records


def pair(bench, groups, names, tokens):
    cases = dict(zip("AB", names, strict=True))
    samples = []
    events = [
        [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(6)]
        for _ in range(STEPS)
    ]
    for step in events:
        for row in step:
            for event in row:
                event.record()

    def run(key):
        group = groups[cases[key]]
        for step in events:
            for row, (_, arm) in zip(step, group, strict=True):
                row[0].record()
                for e, g in zip(row[1:], arm.graphs, strict=True):
                    g.replay()
                    e.record()

    # Read split events only after paired_bench has synchronized its end event.
    last = []

    def consume():
        if not last:
            return
        arm = last.pop()
        totals = [
            sum(row[i].elapsed_time(row[j]) for step in events for row in step) / STEPS
            for i, j in ((0, 1), (1, 2), (2, 3), (0, 3))
        ]
        samples.append((arm, totals))

    def prepare(key):
        consume()
        restore(groups[cases[key]])
        last.append(key)

    def warm():
        consume()
        sample = observe()
        for _ in range(2):
            for key in "AB":
                restore(groups[cases[key]])
                run(key)
        torch.cuda.synchronize()
        return sample

    result = bench.measure(
        lambda: run("A"),
        lambda: run("B"),
        metadata={"arms": cases, "tokens": tokens, "steps": STEPS},
        warmup=WARMUP,
        gap=4,
        prepare=prepare,
        observe=warm,
    )
    consume()
    assert len(samples) == 2 * WARMUP + 32
    measured = samples[2 * WARMUP :]
    assert "".join(k for k, _ in measured) == "".join(bench.ORDERS)
    result["phase_ms"] = measured
    for name in names:
        for _, arm in groups[name]:
            adam.base.valid(arm)
    return result


def run(bench, folder, tokens):
    import cutlass

    idx = 5 if tokens == 4096 else 0
    meta = exact.parent.load(exact.parent.ROOT / str(tokens) / "setup.json")
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert meta["sources"] == exact.parent.sources(idx) and meta["torch"] == str(
        torch.__version__
    )
    folder.mkdir(parents=True, exist_ok=True)
    source = adam.layer.writers.tuned.signature
    info = {
        "device": meta["device"],
        "tokens": tokens,
        "torch": meta["torch"],
        "cutlass": cutlass.__version__,
        "capability": torch.cuda.get_device_capability(),
        "plans": [p["winner"] for p in meta["setup"]],
        "sources": study.sources(idx),
        "driver": source(Path(__file__)),
        "timer": source(Path(bench.__file__)),
        "command": sys.argv,
        "phases": PHASES,
        "start": observe(),
    }
    arms = exact.study.capture.graphs(idx, meta)
    groups, _alive, info["extra_reserved_bytes"] = build(arms)
    info["validated"] = validate(groups)
    print("all variants matched", flush=True)
    info["pairs"] = []
    for names in PAIRS:
        result = pair(bench, groups, names, tokens)
        info["pairs"].append(result)
        print(names, result["summary"]["latency_change_pct"], flush=True)
    info["end"] = observe()
    adam.corpus.control.write(folder / f"timing{tokens}.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, required=True, choices=(4096, 8192))
    args = p.parse_args()
    import paired_bench

    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(paired_bench, args.out, args.tokens)
