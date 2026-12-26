"""Replay native trajectories and counterfactual single updates from NVFP4 states."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import masked_precision_directions as phase
from . import masked_precision_gradients as split
from . import report_masked_precision_gradients as gradients
from . import situ_dense_muon as solver

train = phase.train
STEPS = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    640,
    756,
    896,
    1024,
    1128,
    1221,
    1314,
    1407,
    1500,
)
PAIRS = {
    "backward": ("shadow", "nv"),
    "local": ("prop", "nv"),
    "propagation": ("shadow", "prop"),
    "trajectory": ("mxgrad", "nv"),
    "full": ("mx", "nv"),
}
ROLES = ("q", "k", "v", "o", "gate", "up", "down")
METRICS = ("ref_sq", "test_sq", "diff_sq", "ref_max", "test_max", "diff_max")
FIELDS = ("weight", "raw", "clip", "moment", "look", "solve", "update", "visible")


class Arm(train.DecoderArm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.history == ["deferred"]
        self.history.clear()

    def advance(self, count):
        # The parent normally runs 12 initial updates. Delay them to observe step 1.
        if not hasattr(self, "boundaries"):
            assert self.cursor == 0 and count == 12
            self.history.append("deferred")  # Status line in the parent constructor.
            return
        return super().advance(count)


def params(arm):
    for layer in arm.model.layers:
        yield layer.self_attn.qkv_proj.weight
        yield layer.self_attn.out_proj.weight
        yield layer.mlp.gate_up_proj.weight
        yield layer.mlp.down_proj.weight


def pack(tensors):
    # Rows follow the optimizer's logical matrices. Each Q/K/V head is independent.
    qkv, out, gu, down = (torch.stack(tensors[i::4]) for i in range(4))
    depth = len(tensors) // 4
    return (
        qkv.view(depth, 3, 8, -1),
        out.view(depth, 1, 1, -1),
        gu.view(depth, 2, 1, -1),
        down.view(depth, 1, 1, -1),
    )


def stats(a, b):
    parts = []
    for x, y in zip(a, b, strict=True):
        x, y = x.float(), y.float()
        d = y - x
        parts.append(
            torch.stack(
                [t.square().sum(-1) for t in (x, y, d)]
                + [t.abs().amax(-1) for t in (x, y, d)],
                -1,
            ).flatten(1, 2)
        )
    return torch.cat(parts, 1)


def before(arm):
    opt = arm.opt
    masters = {id(p): m for p, m in opt.ordinary}
    masters.update({id(p): m for p, m, _, _ in opt.embedded})
    return [masters[id(p)] for p in params(arm)]


def norm(arm):
    norms = torch._foreach_norm(
        [p.grad for p in arm.opt.params], 2, dtype=torch.float32
    )
    return torch.linalg.vector_norm(torch.stack(norms))


def step(arm):
    masters = before(arm)
    old = [m.clone() for m in masters]
    ps = list(params(arm))
    arm.advance(1)
    with torch.no_grad():
        n = norm(arm)
        assert n.item() == arm.history[-1][2], (arm.cursor, n.item(), arm.history[-1])
        clip = (1 / (n + 1e-6)).clamp(max=1)
        raw = [p.grad for p in ps]
        arr = {
            "weight": pack(old),
            "raw": pack(raw),
            "clip": pack([g.float() * clip for g in raw]),
            "update": pack([m - b for m, b in zip(masters, old, strict=True)]),
            "visible": pack(
                [p.float() - b.bfloat16().float() for p, b in zip(ps, old, strict=True)]
            ),
        }
        if arm.opt.muon:
            mom, look, solve = {}, {}, {}
            for rows, parts in arm.opt.dense_plan:
                for p, m, buf in parts:
                    mom[id(p)] = buf
                    look[id(p)] = (p.grad.float() * clip).lerp(buf, 0.95).bfloat16()
                x = torch.stack([look[id(p)] for p, _, _ in parts])
                delta = solver._batched_zeropower(
                    x.view(-1, rows, x.shape[-1]),
                    (3.4445, -4.775, 2.0315),
                    5,
                    1e-7,
                    norm_batch=x.shape[1] // rows,
                )
                for item, d in zip(parts, delta.reshape_as(x).unbind(), strict=True):
                    solve[id(item[0])] = d
            for name, v in (("moment", mom), ("look", look), ("solve", solve)):
                arr[name] = pack([v[id(p)] for p in ps])
            expected = []
            for p, b in zip(ps, old, strict=True):
                rows = train.job.split_rows(
                    next(k for k, w in arm.model.named_parameters() if p is w),
                    p.shape[0],
                )
                rate = arm.opt.dense_rates[max(rows, p.shape[1])]
                expected.append(
                    (b * rate[0]).add_(
                        solve[id(p)].float(),
                        alpha=-3e-4 * 0.2 * max(rows, p.shape[1]) ** 0.5,
                    )
                )
            train.job.equal(expected, masters)
        else:
            arr["moment"] = pack([arm.opt.adam.state[m]["exp_avg"] for m in masters])
        return arr


def run(opt, seed):
    parent = gradients.phase.load_pair(gradients.phase.DEFAULT, opt, seed)
    ref = parent["nn"][1]
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid) and ref[
        "torch"
    ] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
        grad="nm",
        cross=True,
    )
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    arms = {
        key: Arm(a, "mx" if key == "mx" else "publish", ids, model_factory=factory)
        for key, factory in (
            ("mx", train.build),
            ("mxgrad", phase.build),
            ("nv", train.build),
            ("shadow", phase.build),
            ("prop", split.build),
        )
    }
    assert all(
        t.init == ref["init"] and phase.tail.names(t) == phase.tail.names(arms["nv"])
        for t in arms.values()
    )
    original = {"mx": "mm", "nv": "nn", "mxgrad": "nm"}
    fields = [k for k in FIELDS if opt == "muon" or k not in ("look", "solve")]
    measurements = []
    logs = []
    for t in STEPS:
        for name in original:
            arm = arms[name]
            while arm.cursor < t - 1:
                arm.advance(min(93, t - 1 - arm.cursor))
        for key in ("shadow", "prop"):
            shadow = arms[key]
            if t > 1:
                phase.tail.copy_state(shadow, list(arms["nv"].opt.state()))
                shadow.cursor = t - 1
                shadow.rng = arms["nv"].rng.clone()
        states = {k: step(arm) for k, arm in arms.items()}
        for name, key in original.items():
            arm = arms[name]
            train.verify(arm, opt)
            assert arm.history == parent[key][1]["history"][parent[key][0]][:t], (
                name,
                t,
            )
        for key in ("shadow", "prop"):
            assert arms[key].history[-1][:2] == arms["nv"].history[-1][:2]
        assert torch.equal(arms["prop"].rng, arms["nv"].rng)
        # Only the local weight derivative differs between prop and nv.
        assert torch.equal(
            arms["nv"].model.embed_tokens.weight.grad,
            arms["prop"].model.embed_tokens.weight.grad,
        )
        # Only propagation differs between shadow and prop. Last SiTU has identical incoming gradient.
        assert torch.equal(
            arms["shadow"].model.layers[-1].mlp.down_proj.weight.grad,
            arms["prop"].model.layers[-1].mlp.down_proj.weight.grad,
        )
        x = torch.stack(
            [
                torch.stack([stats(states[k][f], states[j][f]) for f in fields])
                for k, j in PAIRS.values()
            ]
        )
        assert torch.isfinite(x).all()
        measurements.append(x.cpu().numpy())
        logs.append({k: arm.history[-1] for k, arm in arms.items()})
        del states, x
        print("verified", opt, seed, t, logs[-1]["nv"], flush=True)
    meta = {
        "opt": opt,
        "seed": seed,
        "archive": ref["archive"],
        "init": ref["init"],
        "data": ref["data"],
        "device": ref["device"],
        "torch": ref["torch"],
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
        "steps": STEPS,
        "pairs": PAIRS,
        "fields": fields,
        "metrics": METRICS,
        "logs": logs,
    }
    return np.stack(measurements), meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=train.OPTS)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"{args.opt}{seed}.npz"
            if path.exists():
                raise FileExistsError(path)
            data, meta = run(args.opt, seed)
            with path.open("xb") as f:
                np.savez_compressed(
                    f, data=data, metadata=json.dumps(meta, allow_nan=False)
                )
            print("saved", path, flush=True)
            gc.collect()
