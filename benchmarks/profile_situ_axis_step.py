"""Full-step probe for the normalized 49M H128 study, with fresh training data."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import inductor_prims

from . import (
    eden_sparse,
    situ_axis_pairs,
    situ_axis_rng,
    situ_axis_tiles,
    situ_down_save,
)
from . import profile_eden_factorial as harness
from . import train_eden_projection as train
from .compare_situ_axis_zero import Safe
from .compare_situ_one_pass import config
from .eden_matrix import MODELS, make_ids, parameters
from .muon_projection_replay import Replay
from .profile_projection_muon import phases
from .run_eden_matrix import COUNTS
from .train_dense_situ import make_training_step
from .train_situ_axis_tiles import CONTROL
from .train_situ_one_pass import NAME, SIZES, SPEC

original_finish = situ_down_save.finish


def key(ref):
    # Benchmark only. Participate in the same device seed batch as torch.rand.
    return inductor_prims.seed(ref.device).reshape(1).view(torch.int32)


def finish(tx, tw, peaks, ux, uw, fg, fa, extra, cheap):
    if ux.dtype == torch.int32:
        return situ_axis_tiles.finish(
            tx, tw, peaks, ux, uw, fg, fa, extra, cheap, 64, False, False, True
        )
    return original_finish(tx, tw, peaks, ux, uw, fg, fa, extra, cheap)


def expert(x, g, w, route, *, schedule, **kwargs):
    case, cfg = schedule
    index, weight, inverse = route
    plan = cfg.plan(rotation_size=16, square_weights=True)
    if case == "third":
        return situ_down_save.DownSave.apply(
            x, g, w, weight, index, inverse, plan, "third"
        )
    return situ_axis_pairs.Fork.apply(
        x, g, w, weight, index, inverse, replace(plan, gate_path="fma"), "ssrng"
    )


class Runner:
    def __init__(self, args, ids, case, meta, replay):
        self.ids, self.case, self.position = ids, case, 0

        def configure(model):
            for layer in model.layers:
                layer.mlp = eden_sparse.SparseSiTU(
                    layer.mlp.source, "fixed", tokens=args.batch * args.seq, **args.bank
                )
                layer.mlp.plan = (case, layer.mlp.plan)
                att = layer.self_attn
                for name in ("qkv_proj", "out_proj"):
                    setattr(
                        att,
                        name,
                        train.Projection(
                            getattr(att, name),
                            "mx",
                            args.stack,
                            tokens=args.batch * args.seq,
                        ),
                    )

        def optimizer(model, masters):
            self.masters = masters
            self.opt = train.HiddenMuon(model, masters) if args.muon else None
            self.adam = (
                self.opt.adam
                if args.muon
                else torch.optim.AdamW(
                    masters, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=True
                )
            )
            if replay:
                for g in self.adam.param_groups:
                    g["capturable"] = True
            return self.opt or self.adam

        self.raw, self.model, _, cfg = make_training_step(
            args,
            meta["seed"],
            ids,
            configure=configure,
            optimizer_factory=optimizer,
            grad_clip=args.grad_clip,
        )
        for name in (
            "tokens_hash",
            "init_hash",
            "params",
            "train_hash",
            "validation_hash",
            "torch",
            "device",
        ):
            if meta[name] != cfg[name]:
                raise ValueError(name)
        self.step = Replay(self.raw, ids[0]) if replay else self.raw
        for _ in range(10):
            self.run()
        torch.cuda.synchronize()
        self.rng = torch.cuda.get_rng_state()

    def tensors(self):
        yield from self.model.parameters()
        yield from self.masters
        if self.opt:
            for _, buf, _ in self.opt.banks:
                yield buf
            for group in self.opt.muon.param_groups:
                for v in group["params"]:
                    yield self.opt.muon.state[v]["momentum_buffer"]
        for group in self.adam.param_groups:
            for v in group["params"]:
                s = self.adam.state[v]
                yield from (s["step"], s["exp_avg"], s["exp_avg_sq"])

    def run(self):
        self.position += 1
        return self.step(self.ids[self.position - 1])


def cross(pairs):
    a, b = [pair[0] for pair in pairs.values()]
    return {
        "rng": torch.equal(a.rng, b.rng),
        "equal": all(
            torch.equal(x, y) for x, y in zip(a.tensors(), b.tensors(), strict=True)
        ),
    }


def run(a):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args = parameters(Path("."), NAME, a.opt, "mx")
    args.bank["plan"] = asdict(config(0)[1])
    ids = make_ids(args, a.tokens, False)
    ref = json.loads((CONTROL / NAME / a.opt / "mx-711.json").read_text())
    pairs = {}
    cases = ["third", a.policy]
    for case in cases[::-1] if a.reverse else cases:
        pair = [Runner(args, ids, case, ref, replay) for replay in (False, True)]
        harness.compare_states(pair)
        u, v = (harness.sample(r, 3, verify=True) for r in pair)
        torch.testing.assert_close(u, v, atol=0, rtol=0)
        harness.compare_states(pair)
        pairs[case] = pair
        print("checked", case, u.tolist(), flush=True)
    early = cross(pairs)
    print("early", early, flush=True)
    if a.trace:
        harness.trace(pairs)
        return

    def graphs():
        return torch._dynamo.utils.counters["stats"]["unique_graphs"]

    start = graphs()
    doc = harness.measure(pairs)
    doc.update(
        early=early,
        late=cross(pairs),
        opt=a.opt,
        reverse=a.reverse,
        seed=711,
        init=ref["init_hash"],
        tokens=ref["tokens_hash"],
        phases={},
        recompiles=graphs() - start,
    )
    if doc["recompiles"]:
        raise ValueError("Graph count changed")

    def save():
        a.dest.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")

    save()
    for case, pair in pairs.items():
        profile = {
            k: phases(r, k == "replay")
            for k, r in zip(("direct", "replay"), pair, strict=True)
        }
        harness.compare_states(pair)
        doc["phases"][case] = profile
        print(case, profile["direct"]["cpu"], profile["replay"]["gpu"], flush=True)
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("policy", choices=("corrected", "grouped"))
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with (
        patch.dict(MODELS, {NAME: SPEC}),
        patch.dict(COUNTS, {NAME: SIZES}),
        patch.object(eden_sparse, "situ_eden_routed_experts", expert),
        patch.object(situ_down_save, "finish", finish),
        patch.object(situ_axis_rng, "Direct", Safe),
        patch.object(
            situ_axis_rng,
            "draw_key",
            key if a.policy == "grouped" else situ_axis_rng.draw_key,
        ),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a)
