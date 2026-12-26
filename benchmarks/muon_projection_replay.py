"""Full update replay for the fixed D512 Muon experiment, including fresh metrics."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import harmonic_mean
from unittest.mock import patch

import torch

from . import direct_scale_duration as study
from .train_dense_situ import digest, make_training_step


class Replay:
    """One static training step on its warmed stream, with no extra updates.

    Only for the D512 experiment. Parameters and optimizer state stay resident,
    the LR is constant and no Python-side optimizer counters advance per update.
    Evaluation may read the live weights between steps. Loss and norm need fresh
    storage because the original trainer stacks them every 100 updates.
    """

    # A paired experiment may opt in only if all values carried between
    # replays are allocated outside capture. Metrics are cloned on return.
    pool = None

    def __init__(self, step, example, warmup=8):
        if warmup < 1 or not example.is_cuda or not example.is_contiguous():
            raise ValueError("Expected contiguous CUDA tokens and warmup")
        self.step = step
        self.buf = torch.empty_like(example)
        self.stream = torch.cuda.current_stream(example.device)
        if self.stream == torch.cuda.default_stream(example.device):
            raise ValueError("Warm and capture on a non-default CUDA stream")
        self.graph = None
        self.warmup = warmup
        self.count = 0

    def __call__(self, tokens, *, timing=None):
        if (
            tokens.device != self.buf.device
            or tokens.dtype != self.buf.dtype
            or tokens.shape != self.buf.shape
            or torch.cuda.current_stream(self.buf.device) != self.stream
        ):
            raise ValueError("Changed training input or stream")
        self.buf.copy_(tokens)
        self.count += 1
        if self.count <= self.warmup:
            return self.step(self.buf)
        if self.graph is None:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self.stream, pool=self.pool):
                self.metrics = self.step(self.buf)
            self.graph = g
        if timing is not None:
            timing[0].record()
        self.graph.replay()
        if timing is not None:
            timing[1].record()
        return tuple(x.clone() for x in self.metrics)


def capturable(opt):
    # Fused AdamW keeps its step tensors on GPU, including in ordinary mode.
    for group in opt.adam.param_groups:
        if not group["fused"] or group["lr"] != 3e-4:
            raise ValueError("Expected the fused fixed-rate AdamW groups")
        group["capturable"] = True
    return opt


def state_tensors(model, masters, opt):
    if opt.banks:
        raise ValueError("Expected dense logical Muon matrices")
    yield from model.parameters()
    yield from masters
    for group in opt.muon.param_groups:
        for param in group["params"]:
            yield opt.muon.state[param]["momentum_buffer"]
    for group in opt.adam.param_groups:
        for param in group["params"]:
            state = opt.adam.state[param]
            yield from (state["step"], state["exp_avg"], state["exp_avg_sq"])


def validate(reference, r):
    study.match([reference, r])
    for key in ("seed", "strategy", "board_hash", "rng_hash", "state_hash"):
        if reference[key] != r[key]:
            raise ValueError("Changed " + key)
    if reference["optim_recipe"] != r["optim_recipe"]:
        raise ValueError("Optimizer mismatch")
    for a, b in zip(reference["records"], r["records"], strict=True):
        for k in a.keys() | b.keys():
            if k not in ("tokens_per_second", "peak_allocated") and a.get(k) != b.get(
                k
            ):
                raise ValueError(
                    ("Changed trajectory", a["step"], k, a.get(k), b.get(k))
                )


def rate(r):
    return harmonic_mean(row["tokens_per_second"] for row in r["records"][2:])


def run(root, history, mode, seed, tokens, report, replay):
    label = "replay" if replay else "direct"
    script_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    root = root / label
    ref = study.load(history, mode, seed)
    out = study.path(root, mode, seed)
    if not report:
        if out.exists():
            raise FileExistsError(out)
        args = study.parameters(
            root / mode, study.NAME, "muon", study.arm(mode), steps=study.STEPS
        )
        args.mlp_precision = "fixed"
        args.output.mkdir(parents=True, exist_ok=True)
        ids = study.make_ids(args, tokens, False)
        state = {}

        def setup(*a, **kw):
            factory = kw["optimizer_factory"]

            def make(model, masters):
                opt = factory(model, masters)
                if replay:
                    capturable(opt)
                state.update(model=model, masters=masters, opt=opt)
                return opt

            kw["optimizer_factory"] = make
            step, model, forward, meta = make_training_step(*a, **kw)
            if replay:
                step = Replay(step, ids[0])
                state["runner"] = step
            return step, model, forward, meta

        torch.compiler.reset()
        with (
            patch.object(study.train, "make_training_step", setup),
            patch.object(
                study.train,
                "eden_projection",
                partial(study.probe.projection, mode=mode, reserve=False),
            ),
        ):
            study.train.run(args, seed, ids)
        r = json.loads(out.read_text())
        runner = state.pop("runner", None)
        if replay and (runner.count != study.STEPS or runner.graph is None):
            raise ValueError("Expected complete captured training")
        r.update(
            strategy=mode,
            digest=study.source(),
            dispatch=label,
            script_hash=script_hash,
            board_hash=sha256(
                str(torch.cuda.get_device_properties(0).uuid).encode()
            ).hexdigest(),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            fill_uninitialized=torch.utils.deterministic.fill_uninitialized_memory,
            warmup=runner.warmup if replay else 0,
            replays=runner.count - runner.warmup if replay else 0,
            state_hash=digest(state_tensors(**state)),
            rng_hash=digest([torch.cuda.get_rng_state()]),
        )
        out.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    r = json.loads(out.read_text())
    study.checked(
        r, study.NAME, "muon", study.arm(mode), seed, steps=study.STEPS, mlp_arm="fixed"
    )
    if (
        r["digest"] != study.source()
        or r["strategy"] != mode
        or r["dispatch"] != label
        or r["script_hash"] != script_hash
        or not r["deterministic"]
        or r["fill_uninitialized"]
        or r["warmup"] != (8 if replay else 0)
        or r["replays"] != (study.STEPS - 8 if replay else 0)
    ):
        raise ValueError("Wrong capture study")
    study.match([ref, r])
    if r["optim_recipe"] != ref["optim_recipe"]:
        raise ValueError("Changed optimizer")
    print("COMPLETED", seed, mode, label, rate(r), r["state_hash"], flush=True)
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("modes", nargs="+", choices=study.POLICIES)
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("docs/nvfp4_goal/projection_direct/duration"),
    )
    parser.add_argument("--seed", type=int, choices=study.SEEDS, default=711)
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = parser.parse_args()
    from contextlib import nullcontext

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with (
        patch.dict(study.MODELS, {study.NAME: study.SPEC}),
        patch.dict(study.COUNTS, {study.NAME: (study.PARAMS, study.PARAMS)}),
        nullcontext() if a.report else torch.cuda.stream(torch.cuda.Stream()),
    ):
        records = []
        for i, mode in enumerate(a.modes):
            pair = {}
            for replay in (True, False) if (a.seed + i) % 2 else (False, True):
                pair[replay] = run(
                    a.dest, a.history, mode, a.seed, a.tokens, a.report, replay
                )
            validate(pair[False], pair[True])
            records.extend(pair.values())
            study.match(records)
            if len({r["board_hash"] for r in records}) != 1:
                raise ValueError("Different devices")
            print(
                "MATCHED",
                a.seed,
                mode,
                rate(pair[True]) / rate(pair[False]),
                flush=True,
            )
