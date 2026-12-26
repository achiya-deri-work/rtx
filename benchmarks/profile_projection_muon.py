"""Compare complete D512 Muon steps with and without launch replay."""

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import direct_scale_duration as study
from . import profile_eden_factorial as harness
from .muon_projection_replay import Replay, capturable, state_tensors
from .train_dense_situ import digest, make_training_step


class Projection(study.train.Projection):
    def __init__(self, source, case):
        super().__init__(source, study.arm(case), True, False, study.SPEC.tokens)
        self.case = case

    def forward(self, x):
        if self.case == "mx":
            return super().forward(x)
        return study.probe.projection(
            x.contiguous(), self.weight, mode=self.case, reserve=False
        )


class Runner:
    def __init__(self, ids, case, cfg, replay):
        self.case = case
        self.ids = ids
        self.position = 0
        args = study.parameters(
            Path("."), study.NAME, "muon", study.arm(case), steps=study.STEPS
        )

        def configure(model):
            for layer in model.layers:
                layer.mlp = study.train.StackSiTU(layer.mlp.source, "fixed")
                a = layer.self_attn
                for key in ("qkv_proj", "out_proj"):
                    setattr(a, key, Projection(getattr(a, key), case))

        def optimizer(model, masters):
            self.masters = masters
            self.opt = study.train.HiddenMuon(model, masters)
            return capturable(self.opt) if replay else self.opt

        self.raw, self.model, _, meta = make_training_step(
            args, cfg["seed"], ids, configure=configure, optimizer_factory=optimizer
        )
        for key in (
            "torch",
            "device",
            "train_hash",
            "validation_hash",
            "tokens_hash",
            "init_hash",
            "params",
        ):
            if meta[key] != cfg[key]:
                raise ValueError("Changed " + key)
        self.step = Replay(self.raw, ids[0]) if replay else self.raw
        for _ in range(10):
            self.run()
        torch.cuda.synchronize()
        self.rng = torch.cuda.get_rng_state()

    def tensors(self):
        return state_tensors(self.model, self.masters, self.opt)

    def run(self):
        inp = self.ids[self.position]
        self.position += 1
        return self.step(inp)


PHASES = (
    "start",
    "forward",
    "backward",
    "master_grads",
    "clip",
    "adamw",
    "weight_copy",
)


def phases(runner, replay):
    """Unqueued single steps for diagnosis only. Instrument independently of timing."""
    events = {
        name: torch.cuda.Event(enable_timing=True, external=True) for name in PHASES
    }
    cpu = {}
    buf = torch.empty_like(runner.ids[0])

    def mark(key):
        events[key].record()
        cpu[key] = time.perf_counter_ns()

    def recorded():
        mark("start")
        return runner.raw(buf, mark)

    torch.cuda.set_rng_state(runner.rng)
    if replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = recorded()
    observations = []
    for i in range(18):
        buf.copy_(runner.ids[runner.position])
        runner.position += 1
        torch.cuda.synchronize()
        if replay:
            graph.replay()
        else:
            result = recorded()
        events["weight_copy"].synchronize()
        if not all(torch.isfinite(x).item() for x in result):
            raise ValueError("Nonfinite step")
        gpu = {k: events[a].elapsed_time(events[k]) for a, k in pairwise(PHASES)}
        host = (
            {} if replay else {k: (cpu[k] - cpu[a]) * 1e-6 for a, k in pairwise(PHASES)}
        )
        if i >= 2:
            observations.append({"gpu": gpu, "cpu": host})
    runner.rng = torch.cuda.get_rng_state()
    return {
        **{
            key: {
                p: median(r[key][p] for r in observations) for p in observations[0][key]
            }
            for key in ("gpu", "cpu")
        },
        "samples": observations,
    }


def run(a):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    seeds = study.load(a.history, "mx", 711)
    args = study.parameters(Path("."), study.NAME, "muon", "mx", steps=study.STEPS)
    ids = study.make_ids(args, a.tokens, False)
    pairs = {}
    for case in reversed(study.POLICIES) if a.reverse else study.POLICIES:
        pair = [Runner(ids, case, seeds, replay) for replay in (False, True)]
        harness.compare_states(pair)
        v1, v2 = (harness.sample(r, 3, verify=True) for r in pair)
        torch.testing.assert_close(v1, v2, rtol=0, atol=0)
        harness.compare_states(pair)
        pairs[case] = pair
        print("checked", case, flush=True)
    doc = harness.measure(pairs)
    doc.update(
        reverse=a.reverse,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        fill_uninitialized=torch.utils.deterministic.fill_uninitialized_memory,
        digest=study.source(),
        tokens=seeds["tokens_hash"],
        init=seeds["init_hash"],
        phases={},
    )

    def save():
        a.dest.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")

    save()
    for case, pair in pairs.items():
        profile = {
            label: phases(r, i == 1)
            for i, (label, r) in enumerate(zip(("direct", "replay"), pair, strict=True))
        }
        harness.compare_states(pair)
        profile["state_hash"] = digest(pair[0].tensors())
        doc["phases"][case] = profile
        print(
            "phases",
            case,
            profile["direct"]["cpu"],
            profile["replay"]["gpu"],
            flush=True,
        )
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--history",
        type=Path,
        default=Path("docs/nvfp4_goal/projection_direct/duration"),
    )
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with (
        patch.dict(study.MODELS, {study.NAME: study.SPEC}),
        patch.dict(study.COUNTS, {study.NAME: (study.PARAMS, study.PARAMS)}),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a)
