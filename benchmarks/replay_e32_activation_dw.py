"""Replay the actual optimizer on the same O and V operand interventions."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import train_e32_activation_dw as test

study = test.base.study
STEPS = (1, 16, 64, 384, 756, 1128, 1500)


def selected(arm):
    for layer in arm.model.layers[:2]:
        yield layer.self_attn.qkv_proj.weight
        yield layer.self_attn.out_proj.weight


def untouched(arm):
    covered = {id(p) for p in selected(arm)}
    for p in arm.opt.params:
        if id(p) not in covered:
            yield p.grad
        elif p.size(0) == 1536:
            yield p.grad[:1024]


def collect(arm, saved):
    before = {id(p): t for p, t in zip(study.state(arm), saved, strict=True)}
    ms = {id(p): m for p, m, *_ in (*arm.opt.ordinary, *arm.opt.embedded)}
    buf = {id(p): t for p, _, t, _ in arm.opt.embedded}
    buf.update({id(p): arm.opt.adam.state[m]["exp_avg"] for p, m in arm.opt.ordinary})

    def stack(seq):
        return torch.stack([t[-512:].float() for t in seq])

    p = list(selected(arm))
    gs = stack(w.grad for w in p)
    clip = (1 / (torch.tensor(arm.history[-1][2], device="cuda") + 1e-6)).clamp(max=1)
    moments = stack(buf[id(w)] for w in p)
    out = {
        "raw": gs,
        "moment": moments,
        "update": stack(ms[id(w)] - before[id(ms[id(w)])] for w in p),
    }
    if arm.opt.muon:
        out["look"] = (gs * clip).lerp(moments, 0.95).bfloat16().float()
    return out


def check_composition(values):
    # Each individual X switch must reproduce precisely the corresponding
    # entries of the joint intervention, while all other rows stay fixed.
    for k in ("v", "o"):
        rows = [
            values["vo" if letter == k else "decoded"]["raw"][j]
            for j, letter in enumerate("vovo")
        ]
        assert torch.equal(torch.stack(rows), values[k]["raw"])
    for k in ("vo", "dy", "both"):
        for a, b in zip(values["decoded"]["raw"], values[k]["raw"], strict=True):
            assert not torch.equal(a, b)


def compare(ref, value):
    a, b = ref.flatten(1), value.flatten(1)
    return torch.stack(
        [a.square().sum(1), b.square().sum(1), (a - b).square().sum(1)], 1
    )


def trial(arm, flags, ids, a, ref):
    test.reset(arm, a, ids, ref)
    flags.copy_(torch.tensor(test.FLAGS["nv"], device="cuda"))
    records = []
    for step in STEPS:
        while arm.cursor < step - 1:
            arm.advance(min(step - 1 - arm.cursor, 93))
        assert arm.history == ref["history"]["publish"][: step - 1]
        rng = arm.rng.clone()
        state = [t.detach().clone() for t in study.state(arm)]
        data = {}
        norms = {}
        for key in (*test.FLAGS, "nv"):
            study.restore(arm, state, step - 1, rng)
            flags.copy_(torch.tensor(test.FLAGS[key], device="cuda"))
            arm.advance(1)
            assert arm.history[-1][:2] == ref["history"]["publish"][step - 1][:2]
            if not data:
                other = [t.clone() for t in untouched(arm)]
                target_rng = arm.rng.clone()
            else:
                test.job.equal(untouched(arm), other)
                assert torch.equal(arm.rng, target_rng)
            obs = collect(arm, state)
            if key in data:
                test.job.equal(obs.values(), data[key].values())
            data[key] = obs
            norms[key] = arm.history[-1][2]
        assert arm.history == ref["history"]["publish"][:step]
        check_composition(data)
        assert torch.equal(arm.activation_lut, test.lookup("cuda"))
        delta = compare(data["nv"]["raw"], data["decoded"]["raw"])
        decoded = (delta[:, 2] / delta[:, 0]).sqrt().tolist()
        assert max(decoded) < 0.01
        stats = {
            k: {
                name: compare(data["both"][name], val).tolist()
                for name, val in values.items()
            }
            for k, values in data.items()
        }
        records.append(
            {
                "step": step,
                "norms": norms,
                "stats": stats,
                "unchanged": len(other),
                "decode_error": decoded,
            }
        )
        print(a.opt, a.seed, "replayed", step, flush=True)
        del state, data, other
    assert arm.check(ids[1500:]) == ref["checks"][-1]["validation"]["publish"]
    return records


def run(board, out):
    out.mkdir(exist_ok=True, parents=True)
    arm = None
    for seed in test.archive.SEEDS:
        a, ids, ref, meta, plan = test.train.setup(board, seed)
        if arm is None:
            arm, flags, _ = test.capture(a, ids, ref)
        rows = trial(arm, flags, ids, a, ref)
        files = (__file__, test.__file__, test.job.__file__, study.__file__)
        doc = {
            "meta": meta,
            "plan": plan,
            "rows": rows,
            "source": {
                Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in files
            },
        }
        with (out / f"replay_{a.opt}{seed}.json").open("x") as f:
            json.dump(doc, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    test.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.out)
