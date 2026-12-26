"""Paired full training updates on the larger TinyStories decoder matrix.

Only the 2D residual matrices change dispatch. Routed experts use exactly
the matrix study's independent gate, up and down bank updates in both arms.
"""

import argparse
import csv
import json
import time
from hashlib import sha256
from pathlib import Path

import torch

from . import eden_matrix as matrix
from . import grouped_projection_muon as grouped
from . import profile_grouped_projection_muon as paired
from .eden_sparse import SparseSiTU, expert_step
from .muon_projection_replay import Replay, capturable
from .profile_eden_factorial import compare_states, sample
from .profile_projection_muon import phases
from .save_projection_states import TOKENS, board
from .train_dense_situ import digest, make_training_step
from .train_eden_projection import HiddenMuon, Projection, StackSiTU

ROOT = Path("docs/nvfp4_goal")


class GroupedMatrixMuon(HiddenMuon):
    def step(self):
        for master, views in self.slices:
            for v, g in zip(views, master.grad.chunk(len(views)), strict=True):
                v.grad = g.detach()
        for bank in self.banks:
            expert_step(*bank)
        grouped.grouped_update(self.muon)
        self.adam.step()


def tensors(model, masters, opt):
    yield from model.parameters()
    yield from masters
    for _, buffer, _ in opt.banks:
        yield buffer
    for group in opt.muon.param_groups:
        for param in group["params"]:
            yield opt.muon.state[param]["momentum_buffer"]
    for group in opt.adam.param_groups:
        for param in group["params"]:
            state = opt.adam.state[param]
            yield from (state["step"], state["exp_avg"], state["exp_avg_sq"])


def control(name, mode, seed):
    with (ROOT / "matrix/status.csv").open() as f:
        (row,) = [
            x
            for x in csv.DictReader(f)
            if (x["model"], x["arm"], x["optimizer"], int(x["seed"]))
            == (name, mode, "muon", seed)
        ]
    return json.loads((ROOT / row["file"]).read_text())


class Runner:
    def __init__(self, args, seed, ids, label, replay, ref):
        self.case = args.architecture
        self.position = 0
        self.ids = ids
        self.ops = []
        self.mode = args.projections
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        start = time.perf_counter()

        def configure(model):
            tokens = args.batch * args.seq
            for layer in model.layers:
                source = layer.mlp.source
                if args.sparse:
                    layer.mlp = SparseSiTU(
                        source, self.mode, tokens=tokens, **args.bank
                    )
                else:
                    layer.mlp = StackSiTU(source, self.mode)
                self.ops.append(layer.mlp)
                attn = layer.self_attn
                for key in ("qkv_proj", "out_proj"):
                    op = Projection(
                        getattr(attn, key), self.mode, stack=True, tokens=tokens
                    )
                    self.ops.append(op)
                    setattr(attn, key, op)

        def optimizer(model, masters):
            self.masters = masters
            cls = {"stock": HiddenMuon, "grouped": GroupedMatrixMuon}[label]
            self.opt = cls(model, masters)
            if len(self.opt.banks) != 2 * args.depth * int(args.sparse):
                raise ValueError("Changed expert optimizer")
            if sum(len(v) for _, v in self.opt.slices) != 7 * args.depth:
                raise ValueError("Changed residual optimizer")
            return capturable(self.opt) if replay else self.opt

        self.raw, self.model, self.forward, meta = make_training_step(
            args, seed, ids, configure=configure, optimizer_factory=optimizer
        )
        for key in (
            "torch",
            "device",
            "params",
            "train_hash",
            "validation_hash",
            "tokens_hash",
            "init_hash",
            "steps",
        ):
            if meta[key] != ref[key]:
                raise ValueError((key, meta[key], ref[key]))
        self.step = Replay(self.raw, ids[0]) if replay else self.raw
        for _ in range(10):
            self.run()
        torch.cuda.synchronize()
        self.rng = torch.cuda.get_rng_state()
        self.setup = {
            "first_ten_s": time.perf_counter() - start,
            "peak_increment": torch.cuda.max_memory_allocated() - baseline,
            "retained_increment": torch.cuda.memory_allocated() - baseline,
        }

    def run(self):
        x = self.ids[self.position]
        self.position += 1
        return self.step(x)

    def tensors(self):
        return tensors(self.model, self.masters, self.opt)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        result = {}
        for label, mode in (("native", self.mode), ("common", "bf16")):
            for op in self.ops:
                op.mode = mode
            metrics = torch.stack(
                [torch.stack(self.forward(t)) for t in self.ids[self.position :]]
            ).mean(0)
            if not metrics.isfinite().all():
                raise ValueError("Nonfinite held-out output")
            result[label] = {"loss": metrics[0].item(), "accuracy": metrics[1].item()}
        for op in self.ops:
            op.mode = self.mode
        self.model.train()
        return result


def run(output, name, mode, reverse, replay):
    if output.exists():
        raise FileExistsError(output)
    seed = 712 if reverse else 711
    args = matrix.parameters(Path("."), name, "muon", mode)
    ref = control(name, mode, seed)
    ids = matrix.make_ids(args, TOKENS, False)
    runners = {}
    for label in reversed(paired.LABELS) if reverse else paired.LABELS:
        runners[label] = Runner(args, seed, ids, label, replay, ref)
        print(label, runners[label].setup, flush=True)
    pair = [runners[k] for k in paired.LABELS]
    checks = []

    def check():
        compare_states(pair)
        checks.append(pair[0].position)
        print("EXACT", name, mode, checks[-1], flush=True)

    check()
    torch.testing.assert_close(
        *[sample(r, 3, verify=True) for r in pair], rtol=0, atol=0
    )
    check()
    rows, tables = paired.measure({name: pair}, reverse)
    check()
    phase = {k: phases(r, replay) for k, r in runners.items()}
    check()
    # Continue from the timed updates, alternating to bound temporary memory.
    while pair[0].position < args.steps:
        count = min(64, args.steps - pair[0].position)
        torch.testing.assert_close(
            *[sample(r, count, verify=True) for r in pair], rtol=0, atol=0
        )
        check()
    scores = {k: r.evaluate() for k, r in runners.items()}
    if scores["stock"] != scores["grouped"]:
        raise ValueError(scores)
    record = {
        "architecture": name,
        "model": args.model_spec,
        "mode": mode,
        "seed": seed,
        "replay": replay,
        "reverse": reverse,
        "board_hash": board(),
        "recipe_id": args.recipe_id,
        "hashes": {
            Path(src).name: sha256(Path(src).read_bytes()).hexdigest()
            for src in (__file__, grouped.__file__, paired.__file__)
        },
        "control": {
            k: ref[k]
            for k in ("params", "init_hash", "tokens_hash", "torch", "device", "steps")
        },
        "setup": {k: r.setup for k, r in runners.items()},
        "orders": paired.ORDERS,
        "batch": paired.BATCH,
        "samples": rows,
        "tables": tables,
        "phases": phase,
        "verified_steps": checks,
        "scores": scores,
        "final_state": digest(pair[0].tensors()),
        "rng": digest([pair[0].rng]),
    }
    with output.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print("FINAL", name, mode, scores["stock"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("name", choices=matrix.MODELS)
    parser.add_argument("mode", choices=("fixed", "mx"))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--direct", action="store_true")
    a = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.output, a.name, a.mode, a.reverse, not a.direct)
