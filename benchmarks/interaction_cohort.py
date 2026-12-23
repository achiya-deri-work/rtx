"""Collect distinct training-block searches, plus isolated two-axis contrasts."""

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from . import model_autotune as suite
from . import tuning_regression as panel

DEVICES = panel.DEVICES
EFFORTS = (*panel.EFFORTS, "extensive")
SEED = 12222026


def models():
    """Four common controls, then 48 dense and 48 routed training shapes."""
    result = [
        suite.MODELS["dense512"],
        suite.MODELS["moe512"],
        suite.MODELS["dense1024"],
        suite.Model(768, 12, 12, 3, (1024,) * 4, 256, 16, 2, causal=True),
    ]
    rng = random.Random(SEED)
    for j in range(96):
        moe = j % 2
        mobile = j >= 64
        while True:
            width, d = rng.choice(
                [(256, 64), (512, 64), (512, 128), (768, 64), (1024, 128), (1024, 64)]
                + ([] if mobile else [(1536, 64), (1536, 128), (2048, 128), (2048, 64)])
            )
            heads = width // d
            kv = heads if (j // 2) % 2 == 0 else heads // rng.choice([2, 4])
            tokens = rng.choice(
                [1024, 2048, 3072, 4096, 6144, 8192]
                + ([] if mobile else [12288, 16384])
            )
            if j % 8 < 4:
                length = rng.choice(
                    [
                        s
                        for s in (256, 512, 1024, 2048, 4096, 8192)
                        if tokens % s == 0 and tokens // s <= 64
                    ]
                )
                lengths = (length,) * (tokens // length)
            else:
                # Pack multiples of 64 with a short tail. Attention varies
                # per sample. Experts share a single routing pool.
                pieces = []
                left = tokens
                while left:
                    n = min(
                        left, rng.choice((256, 384, 576, 768, 1024, 1600, 2304, 3136))
                    )
                    pieces.append(n)
                    left -= n
                if len(set(pieces)) < 2 or len(pieces) > 64:
                    continue
                lengths = tuple(pieces)
            depth = rng.choice((6, 8, 12, 16, 24))
            causal = bool((j // 8 + j // 4 + j // 2) % 2)
            if moe:
                experts = rng.choice([8, 16, 32, 64])
                top = rng.choice([2, 4, 6])
                hidden = rng.choice([128, 256, 384, 512])
                if tokens * top // experts < 128 or (
                    mobile and width * hidden * experts > 12 << 20
                ):
                    continue
                shared = rng.choice([0, 0, 128, 256, 512])
                recipe = rng.choice(["ordinary", "projected"])
            else:
                experts = top = shared = 0
                hidden = 128 * round(width * rng.choice([2, 8 / 3, 3, 4]) / 128)
                recipe = rng.choice(
                    ["ordinary", "projected", "saved", "projected_saved", "fused"]
                )
            spec = suite.Model(
                width,
                depth,
                heads,
                kv,
                lengths,
                hidden,
                experts,
                top,
                shared,
                causal,
                recipe,
            )
            if all(replace(m, depth=depth) != spec for m in result):
                result.append(spec)
                break
    return result


def jobs(device):
    rank = DEVICES.index(device)
    # Every arm uses a separate empty winner directory. Counterbalance
    # effort order while covering all assigned shapes before the second pass.
    indices = (
        [*range(4), *range(4 + 32 * rank, 36 + 32 * rank)]
        if rank < 2
        else [*range(4), *range(68 + 16 * (rank - 2), 84 + 16 * (rank - 2))]
    )
    for wave in range(3):
        for i in indices:
            yield i, EFFORTS[(wave + i + rank + 1) % 3]
    for i in indices:
        if i < 4 or i % 8 in (0, 1):
            yield i, "extensive"


def design(adapter, parent, rng):
    """Random legal 2x2 independent of measured child scores."""
    from rtx.autotune.interactions import apply_group, mutation_groups

    groups = [g for g in mutation_groups(adapter) if len(g.axes) == 2]
    if not groups:
        return None
    rng.shuffle(groups)
    for i in range(64):
        g = groups[i % len(groups)]
        edits = [(key, rng.choice(v)) for key, v in zip(g.axes, g.domains, strict=True)]
        arms = [
            apply_group(adapter, parent, subset)
            for subset in ([], edits[:1], edits[1:], edits)
        ]
        if len({adapter.config_id(a) for a in arms}) != 4 or any(
            adapter.rejection(a) is not None for a in arms
        ):
            continue
        return g.name, edits, arms
    return None


def contrasts(adapter, result, seed):
    from rtx.autotune.outcomes import raise_if_fatal_device_context_error

    rng = random.Random(seed)
    selected = design(adapter, result.config, rng)
    if not selected:
        return None
    group, edits, arms = selected
    order = list(range(4))
    rng.shuffle(order)
    records = []
    for i in [*order, *reversed(order)]:
        start = time.monotonic()
        outcome = adapter.evaluate(arms[i])
        raise_if_fatal_device_context_error(outcome.error)
        records.append(
            {
                "arm": i,
                "elapsed_s": time.monotonic() - start,
                "eligible": outcome.timing_eligible,
                "outcome": outcome.as_dict(),
            }
        )
        if not outcome.successful:
            break
    return {
        "session": result.session_id,
        "family": adapter.context.family,
        "group": group,
        "edits": edits,
        "arms": [
            {
                "config_id": adapter.config_id(a),
                "config": adapter.serialize(a),
                "features": adapter.features(a),
            }
            for a in arms
        ],
        "records": records,
    }


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def journals(cache):
    out = {}
    for name in ("observations", "sessions", "events"):
        out[name] = [
            r for f in sorted(cache.rglob(name + ".jsonl")) for r in load_lines(f)
        ]
    out["winners"] = [
        json.loads(f.read_text())
        for f in sorted((cache / "runtime_winners").rglob("*.json"))
    ]
    if not out["observations"] or not out["winners"]:
        raise RuntimeError("no cold measurements")
    return out


def write_gz(path, data):
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", compresslevel=3) as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)


def worker(root, device, index, effort):
    import torch

    from rtx.autotune.attention_plans import _errors
    from rtx.autotune.orchestrator import AutotuneOrchestrator
    from rtx.autotune.outcomes import raise_if_fatal_device_context_error

    spec = models()[index]
    env = panel.metadata()
    if device.split("-")[0] not in env["gpu"]:
        raise RuntimeError("device mismatch")
    start = time.monotonic()
    before = panel.observe()
    policy = replace(suite.effort(effort), seed=SEED + index)
    path = root / f"m{index:03d}-{effort}"
    cache = path / "cache"
    cache.mkdir(parents=True, exist_ok=False)
    extra = []
    original = AutotuneOrchestrator.tune

    def instrument(tuner):
        result = original(tuner)
        # Benchmark-only follow-up. Never feed probe results back into
        # promotion, UCB, the trial history or the production winner.
        if (
            effort in ("thorough", "extensive")
            and "grouped_mutation" in tuner.strategies
        ):
            try:
                check = contrasts(
                    tuner.adapter,
                    result,
                    policy.seed + len(extra) + 1000 * EFFORTS.index(effort),
                )
                if check:
                    extra.append(check)
            except (ValueError, RuntimeError, TypeError, AssertionError) as exc:
                raise_if_fatal_device_context_error(exc)
                extra.append({"session": result.session_id, "error": str(exc)[:500]})
        return result

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with patch.object(AutotuneOrchestrator, "tune", instrument):
            block, x, tables, dy, plan = suite.prepare(spec, cache, "mxfp8", policy)
        prepared = time.monotonic() - start
        graph, values, step = suite.capture(
            block, x, tables, dy, True, round_residual=True
        )
        checks = []
        gen = torch.Generator(device="cuda").manual_seed(812)
        for _ in range(2):
            with torch.no_grad():
                x.normal_(generator=gen)
                dy.normal_(generator=gen)
            graph.replay()
            errors = _errors(values, step(), 0.01)
            if errors is None:
                raise FloatingPointError("compiled replay failed")
            checks.append(errors)
        samples = []
        for _ in range(5):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(8):
                graph.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) / 8)
    data = journals(cache)
    row = dict(
        schema=1,
        model=index,
        spec=asdict(spec),
        device=device,
        effort=effort,
        policy=asdict(policy),
        env=env,
        before=before,
        after=panel.observe(),
        seed=810,
        plan=plan.index,
        parameters_per_block=sum(p.numel() for p in block.parameters()),
        replay_errors=checks,
        block_ms=samples,
        peak_bytes=torch.cuda.max_memory_allocated(),
        prepare_with_probes_s=prepared,
        total_s=time.monotonic() - start,
        contrasts=extra,
        **data,
    )
    write_gz(root / (path.name + ".json.gz"), row)
    print("complete", path.name, len(data["observations"]), len(extra), flush=True)


def available(root, device):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]

    def smi(query):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu,
                "--query-" + query,
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()

    if smi("compute-apps=pid"):
        return False
    free, busy, temp = map(
        float, smi("gpu=memory.free,utilization.gpu,temperature.gpu").split(",")
    )
    mobile = "laptop" in device
    return (
        free >= (5500 if mobile else 21000)
        and busy <= (40 if mobile else 12)
        and temp < 80
        and shutil.disk_usage(root).free > 15 * 2**30
    )


def run(root, device):
    root.mkdir(parents=True, exist_ok=True)
    # Keep the scheduler CUDA-free so the child is the only compute PID.
    uuid = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    queue = list(jobs(device))
    manifest = {
        "models": [asdict(m) for m in models()],
        "queue": queue,
        "device": device,
        "source": panel.source_id(),
        "uuid": uuid,
        "worker": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(
        json.dumps(manifest)
    ):
        raise ValueError("manifest changed, use a fresh cohort")
    panel.write(path, manifest)
    failures = 0
    for i, effort in queue:
        key = f"m{i:03d}-{effort}"
        if (root / (key + ".json.gz")).exists():
            continue
        while not available(root, device):
            print("waiting for headroom", time.ctime(), flush=True)
            if (root / "STOP").exists():
                return
            time.sleep(60)
        if (root / "STOP").exists():
            return
        # Preserve interrupted journals. Each new process starts cold.
        old = root / key
        if old.exists():
            old.rename(root / f"{key}.incomplete-{time.time_ns()}")
        print("starting", key, time.ctime(), flush=True)
        with (root / (key + ".log")).open("a") as log:
            code = subprocess.call(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.interaction_cohort",
                    "worker",
                    str(root.parent),
                    device,
                    "--index",
                    str(i),
                    "--effort",
                    effort,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if code:
            print("failure", key, code, flush=True)
            failures += 1
            if failures >= 3:
                raise RuntimeError("three consecutive failures, inspect logs")
        else:
            print("finished", key, time.ctime(), flush=True)
            failures = 0
    missing = [
        f"m{i:03d}-{e}"
        for i, e in queue
        if not (root / f"m{i:03d}-{e}.json.gz").exists()
    ]
    print("queue ended", device, "missing", missing, flush=True)
    if missing:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "worker"))
    p.add_argument("root", type=Path)
    p.add_argument("device", choices=DEVICES)
    p.add_argument("--index", type=int, choices=range(100))
    p.add_argument("--effort", choices=EFFORTS)
    args = p.parse_args()
    root = args.root.resolve() / args.device
    if args.mode == "run":
        run(root, args.device)
    else:
        if args.index is None or args.effort is None:
            p.error("worker requires a model index and effort")
        worker(root, args.device, args.index, args.effort)


if __name__ == "__main__":
    main()
