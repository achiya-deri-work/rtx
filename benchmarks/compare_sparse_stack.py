"""Compare two RTX trees on one GPU, with separate persistent compiler processes.

Run as a module from the candidate checkout. Both processes use this
benchmark suite. The reference root must contain a compatible rtx package.
"""

import argparse
import json
import multiprocessing as mp
import statistics
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

from benchmarks.bench_saved_activations import ORDERS, receive


def worker(pipe, root, args):
    try:
        sys.path.insert(0, str(root))
        import torch

        import rtx

        if Path(rtx.__file__).resolve().parent != root / "rtx":
            raise ValueError(f"Unexpected RTX package {rtx.__file__}")
        sys.path.pop(0)
        from benchmarks.profile_sparse_moe import load
        from benchmarks.profile_sparse_stack import HardRoutingPlan, signature
        from benchmarks.sparse_speed import make

        plans = []
        original = HardRoutingPlan.launch_into

        def launch(plan, scores, out):
            if all(plan is not other for other in plans):
                plans.append(plan)
            return original(plan, scores, out)

        with torch.cuda.stream(torch.cuda.Stream()):
            torch.manual_seed(841)
            state, batches = load(args, 100)
            with patch.object(HardRoutingPlan, "launch_into", launch):
                trainer = make(
                    state,
                    batches[-1],
                    "compact",
                    "nvfp4",
                    attention="mxfp8",
                    outer_scales="hybrid",
                )
            if len(plans) != 8 or float(trainer.lr) != 0:
                raise ValueError("Expected eight routing plans and frozen weights")
            graph = next(iter(trainer.graphs.values()))[0]
            checks = []
            for batch in batches:
                loss, hit = trainer.replay(batch)
                checks.append({**signature(plans, loss), "hits": int(hit)})
            trainer.outer.check()
            pipe.send(
                {
                    "device": torch.cuda.get_device_name(),
                    "torch": str(torch.__version__),
                    "allocated": torch.cuda.memory_allocated(),
                    "checks": checks,
                }
            )
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            while (update := pipe.recv()) is not None:
                a.record()
                for _ in range(args.repeats):
                    graph.replay()
                    if update:
                        trainer.update_graph.replay()
                b.record()
                b.synchronize()
                pipe.send(a.elapsed_time(b) / args.repeats)
    except EOFError:
        return
    except Exception:  # noqa: BLE001 - forward worker failures to the parent
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def compare(args):
    ctx = mp.get_context("spawn")
    root = Path(__file__).resolve().parents[1]
    workers, pipes, report = {}, {}, {}
    try:
        for arm, path in (("A", args.reference_root.resolve()), ("B", root)):
            pipes[arm], child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(child, path, args))
            p.start()
            child.close()
            workers[arm] = p
            report[arm] = receive(pipes[arm])
        for i, (a, b) in enumerate(
            zip(report["A"]["checks"], report["B"]["checks"], strict=True)
        ):
            if a != b:
                raise ValueError(f"Mismatch at window {i}: {a} vs {b}")
        report["windows"] = report["A"].pop("checks")
        del report["B"]["checks"]
        report.update(repeats=args.repeats, gap_s=4, lr=0)

        def sample(key, update):
            pipes[key].send(update)
            return receive(pipes[key])

        for key in "AB" * 5:
            sample(key, True)
        for phase, update in (("step", True), ("model", False)):
            groups = []
            for i, order in enumerate(ORDERS):
                if i:
                    time.sleep(4)
                group = {"order": order, "A": [], "B": []}
                for key in order:
                    group[key].append(sample(key, update))
                groups.append(group)
            a, b = (
                statistics.median(x for g in groups for x in g[key]) for key in "AB"
            )
            report[phase] = {"groups": groups, "median_ms": [a, b], "speedup": a / b}
            print(phase, a, b, a / b, flush=True)
        return report
    finally:
        for key, process in workers.items():
            pipes[key].close()
            process.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Need at least one replay per sample")
    args.output.write_text(json.dumps(compare(args), allow_nan=False))
