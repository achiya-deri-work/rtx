"""Compare direct compiled dispatch with replay of the complete AdamW step.

Each pair uses independent models, FP32 masters, gradient buffers and optimizer
state. Only the input buffer is copied before each step. Test matching trajectories
and CUDA RNG progression before interpreting any timings.
"""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from .compare_situ_backward import ORDERS
from .eden_factorial import RECIPE, STEPS, controls
from .eden_matrix import make_ids, parameters, recipe_id
from .score_nvfp4_goal import quantile
from .train_dense_situ import digest, make_training_step
from .train_eden_projection import Projection, StackSiTU

CASES = {
    "mx": ("mx", "mx"),
    "projection": ("fixed", "mx"),
    "compact": ("fixed", "mx"),
    "situ": ("mx", "fixed"),
    "fixed": ("fixed", "fixed"),
}
CATCHUP = 8
BATCH = 8


class Runner:
    def __init__(self, ids, case, control, replay):
        self.ids = ids
        self.case = case
        self.graph = None
        self.position = 0
        proj, mlp = CASES[case]
        args = parameters(Path("."), "dense32", "adamw", proj, steps=STEPS)

        def setup(model):
            for layer in model.layers:
                layer.mlp = StackSiTU(layer.mlp.source, mlp)
                attn = layer.self_attn
                for key in ("qkv_proj", "out_proj"):
                    op = Projection(
                        getattr(attn, key),
                        proj,
                        stack=True,
                        compact_o=case == "compact" and key == "out_proj",
                    )
                    setattr(attn, key, op)

        def optimizer(_model, masters):
            self.opt = torch.optim.AdamW(
                masters,
                lr=3e-4,
                weight_decay=0.1,
                betas=(0.9, 0.95),
                fused=True,
                capturable=replay,
            )
            self.masters = masters
            return self.opt

        self.step, self.model, _, meta = make_training_step(
            args,
            control["seed"],
            ids,
            configure=setup,
            optimizer_factory=optimizer,
            grad_clip=1.0,
        )
        for key in (
            "device",
            "torch",
            "train_hash",
            "validation_hash",
            "init_hash",
            "params",
        ):
            if meta[key] != control[key]:
                raise ValueError(key)
        self.buf = ids[0].clone()
        for _ in range(CATCHUP):
            self.run()
        torch.cuda.synchronize()
        if replay:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                self.out = self.step(self.buf)
            self.graph = graph
        self.rng = torch.cuda.get_rng_state()

    def run(self):
        self.buf.copy_(self.ids[self.position])
        self.position += 1
        if self.graph is None:
            return self.step(self.buf)
        self.graph.replay()
        return self.out

    def tensors(self):
        # Weight equality alone could hide differences in the FP32 optimizer.
        for param, master in zip(self.model.parameters(), self.masters, strict=True):
            state = self.opt.state[master]
            yield from (
                param,
                master,
                state["step"],
                state["exp_avg"],
                state["exp_avg_sq"],
            )


def compare_states(pair):
    if pair[0].position != pair[1].position or not torch.equal(
        pair[0].rng, pair[1].rng
    ):
        raise ValueError(("Changed steps or CUDA RNG", pair[0].case))
    for i, (a, b) in enumerate(zip(pair[0].tensors(), pair[1].tensors(), strict=True)):
        if not torch.equal(a, b):
            raise ValueError(
                (
                    "Changed model or optimizer",
                    pair[0].case,
                    pair[0].position,
                    i,
                    (a - b).abs().max().item(),
                )
            )


def sample(runner, count, *, verify=False):
    torch.cuda.set_rng_state(runner.rng)
    torch.cuda.synchronize()
    started = time.perf_counter()
    observations = []
    for _ in range(count):
        loss, norm = runner.run()
        if verify:
            observations.append(torch.stack([loss, norm]))
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000 / count
    runner.rng = torch.cuda.get_rng_state()
    if verify:
        values = torch.stack(observations)
        if not values.isfinite().all():
            raise ValueError("Non-finite trajectory")
        return values
    return elapsed


def summary(samples):
    return {f"p{k}": quantile(samples, k / 100) for k in (50, 95, 99)}


def measure(pairs):
    values = {case: [[], []] for case in pairs}
    ordered = []
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        for j, c in enumerate(order):
            keys = list(pairs)
            offset = (j + 2 * i) % len(keys)
            keys = keys[offset:] + keys[:offset]
            if i in (1, 2):
                keys.reverse()
            for case in keys:
                mode = int(c == "B")
                elapsed = sample(pairs[case][mode], BATCH)
                values[case][mode].append(elapsed)
                ordered.append([case, mode, elapsed])
    rows = {}
    for case, (direct, replay) in values.items():
        pair = pairs[case]
        compare_states(pair)
        rows[case] = {
            "direct": summary(direct),
            "replay": summary(replay),
            "speedup": median(direct) / median(replay),
            "steps": pair[0].position,
            "master_hash": digest(pair[0].masters),
        }
        print(case, rows[case], flush=True)
    return {"ms": rows, "samples": ordered, "updates_per_sample": BATCH}


def trace(pairs):
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for case, pair in pairs.items():
        for _ in range(5):
            for i, runner in enumerate(pair):
                torch.cuda.set_rng_state(runner.rng)
                with torch.cuda.nvtx.range(f"training_{case}_{i}"):
                    runner.run()
                    torch.cuda.synchronize()
                runner.rng = torch.cuda.get_rng_state()
    torch.cuda.cudart().cudaProfilerStop()
    for pair in pairs.values():
        compare_states(pair)


def profile(a):
    if recipe_id() != RECIPE:
        raise ValueError("Restore the pre-store recipe before profiling")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = not a.no_fill
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    control = controls(a.controls, "dense32", "adamw")[0]["mx"][0]
    ids = make_ids(
        parameters(Path("."), "dense32", "adamw", "mx", steps=STEPS), a.tokens, False
    )
    pairs = {}
    for case in a.cases:
        print("prepare", case, flush=True)
        pair = pairs[case] = [
            Runner(ids, case, control, replay) for replay in (False, True)
        ]
        compare_states(pair)
        baseline, candidate = (sample(r, 3, verify=True) for r in pair)
        torch.testing.assert_close(baseline, candidate, rtol=0, atol=0)
        compare_states(pair)
        print("checked", case, pair[0].position, flush=True)
    if a.trace:
        trace(pairs)
        return
    doc = measure(pairs)
    doc.update(
        device=control["device"],
        deterministic=torch.are_deterministic_algorithms_enabled(),
        fill_uninitialized=torch.utils.deterministic.fill_uninitialized_memory,
        torch=control["torch"],
        init=control["init_hash"],
        recipe=RECIPE,
        peak=torch.cuda.max_memory_allocated(),
    )
    a.out.write_text(json.dumps(doc, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--no-fill", action="store_true")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        profile(a)
