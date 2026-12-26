"""Full compiled E36 training steps with isolated optimizer and model state."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_eden_projection import eden_projection

from .compare_situ_backward import ORDERS
from .eden_banks import identity, settings
from .eden_banks_cross import SOURCE, STEPS
from .eden_matrix import OPTIMIZERS, make_ids
from .eden_sparse import SparseSiTU
from .profile_eden_factorial import summary
from .report_eden_bank_projections import summarize
from .report_eden_banks_cross import load
from .train_dense_situ import digest, make_training_step
from .train_eden_projection import HiddenMuon, Projection

SIZE = 8
CASES = ("original", "mixed", "mx", "tuned")
PHASES = ("forward", "backward", "master_grads", "clip", "optimizer", "weight_copy")


def plans(base):
    answers = []
    for i in (0, 1):
        data = json.loads((base / "e36_cross" / f"xproj{i}.json").read_text())
        if not all(
            r["passed"]
            for r in summarize(data)
            if r["plan"] == "search" and r["target"]
        ):
            raise ValueError("Unqualified plan")
        answers.append(
            {
                r["shape"][-1]: r["trials"]["nv"][r["search"]["pick"]["nv"]]["config"]
                for r in data["rows"]
            }
        )
    if answers[0] != answers[1]:
        raise ValueError("Different winners across devices")
    return answers[0]


class Selected(Projection):
    def __init__(self, layer, options):
        super().__init__(layer, "fixed", stack=True, tokens=7680)
        self.options = options[self.weight.shape[0]]

    def forward(self, x):
        return eden_projection(x.contiguous(), self.weight, **self.options)


class Runner:
    def __init__(self, case, ids, opt, control, options):
        self.ids = ids
        self.position = 0
        self.case = case
        args = settings(Path("."), opt, "mx" if case == "mx" else "constant", STEPS)

        def setup(model):
            for layer in model.layers:
                layer.mlp = SparseSiTU(
                    layer.mlp.source, args.projections, tokens=7680, **args.bank
                )
                if json.loads(json.dumps(layer.mlp.metadata())) != control["experts"]:
                    raise ValueError("Expert schedule changed")
                attn = layer.self_attn
                for key in ("qkv_proj", "out_proj"):
                    before = getattr(attn, key)
                    if case == "tuned":
                        new = Selected(before, options)
                    else:
                        new = Projection(
                            before,
                            "fixed" if case == "original" else "mx",
                            stack=True,
                            tokens=7680,
                        )
                    setattr(attn, key, new)

        def optimizer(model, masters):
            self.masters = masters
            self.opt = (
                HiddenMuon(model, masters)
                if args.muon
                else torch.optim.AdamW(
                    masters, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=True
                )
            )
            return self.opt

        self.step, self.model, _, meta = make_training_step(
            args, 711, ids, configure=setup, optimizer_factory=optimizer, grad_clip=1.0
        )
        if any(
            meta[k] != control[k]
            for k in (
                "seed",
                "device",
                "torch",
                "init_hash",
                "train_hash",
                "tokens_hash",
                "validation_hash",
                "params",
            )
        ):
            raise ValueError("Changed inputs or recipe")
        self.rng = torch.cuda.get_rng_state()
        self.markers = [
            torch.cuda.Event(enable_timing=True) for _ in range(1 + len(PHASES))
        ]

    def tensors(self):
        yield from self.model.parameters()
        yield from self.masters
        yield from (m.grad for m in self.masters)
        if isinstance(self.opt, HiddenMuon):
            yield from (bank[1] for bank in self.opt.banks)
            opts = (self.opt.muon, self.opt.adam)
        else:
            opts = (self.opt,)
        for opt in opts:
            for state in opt.state.values():
                for key in sorted(state):
                    yield state[key]

    def sample(self, count, trace=False):
        torch.cuda.set_rng_state(self.rng)
        labels = []

        def mark(name):
            labels.append(name)
            self.markers[len(labels)].record()

        values = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        if trace:
            self.markers[0].record()
        for _ in range(count):
            values.append(self.step(self.ids[self.position], mark if trace else None))
            self.position += 1
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000 / count
        self.rng = torch.cuda.get_rng_state()
        vals = torch.stack([torch.stack(pair) for pair in values])
        if not torch.isfinite(vals).all():
            raise ValueError("Nonfinite training")
        if trace:
            if labels != [
                "forward",
                "backward",
                "master_grads",
                "clip",
                "adamw",
                "weight_copy",
            ]:
                raise ValueError(labels)
            return {
                k: a.elapsed_time(b)
                for k, a, b in zip(
                    PHASES, self.markers[:-1], self.markers[1:], strict=True
                )
            }
        return {"ms": elapsed, "end": self.position, "last": vals[-1].tolist()}


def check(runners):
    a, b = runners["original"], runners["tuned"]
    if a.position != b.position or not torch.equal(a.rng, b.rng):
        raise ValueError("Changed CUDA RNG or updates")
    for i, (x, y) in enumerate(zip(a.tensors(), b.tensors(), strict=True)):
        if not torch.equal(x, y):
            raise ValueError(
                ("Different step", a.position, i, x.shape, (x - y).abs().max().item())
            )
    print("MATCH", a.position, flush=True)
    return digest(a.masters)


def sequence(order, group):
    others = CASES[:-1]
    i = 0
    for c in order:
        if c == "B":
            yield "tuned"
        else:
            offset = (i + group) % len(others)
            keys = others[offset:] + others[:offset]
            yield from keys if group in (0, 3) else reversed(keys)
            i += 1


def run(base, opt, tokens, reverse):
    if identity() != SOURCE:
        raise ValueError("Use archived source")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    controls = load(base / "e36", base / "e36_cross")
    ids = make_ids(settings(Path("."), opt, "mx", STEPS), tokens, False)
    options = plans(base)
    runners = {}
    hashes = {}
    for case in (
        ("tuned", "original", "mx", "mixed")
        if reverse
        else ("original", "tuned", "mixed", "mx")
    ):
        print("START", case, flush=True)
        policy = {
            "original": "constant",
            "tuned": "constant",
            "mixed": "situ_constant",
            "mx": "mx",
        }[case]
        r = runners[case] = Runner(case, ids, opt, controls[opt, policy, 711], options)
        print(r.sample(1), flush=True)
        if len(runners) == 2:
            hashes["1"] = check(runners)
    for r in runners.values():
        r.sample(7)
    hashes["8"] = check(runners)
    groups = []
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        group = []
        for key in sequence(order, i):
            group.append({"arm": key, **runners[key].sample(SIZE)})
        groups.append(group)
        step = runners["tuned"].position
        hashes[str(step)] = check(runners)
        print(
            i,
            {k: median(x["ms"] for x in group if x["arm"] == k) for k in CASES},
            flush=True,
        )
    traces = {k: [] for k in CASES}
    for i in range(12):
        for k in CASES if i % 2 else CASES[::-1]:
            traces[k].append(runners[k].sample(1, True))
    hashes[str(runners["tuned"].position)] = check(runners)
    return {
        "optimizer": opt,
        "seed": 711,
        "source": SOURCE,
        "options": options,
        "reverse": reverse,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "input_hash": digest([ids]),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "samples": groups,
        "updates_per_sample": SIZE,
        "phase_ms": traces,
        "master_matches": hashes,
        "ms": {
            k: summary([r["ms"] for g in groups for r in g if r["arm"] == k])
            for k in CASES
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument("--tokens", required=True, type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use an empty destination")
    result = run(a.base, a.opt, a.tokens, a.reverse)
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
