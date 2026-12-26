"""Paired one-step projection interventions on trained FP32 Muon states.

The three bits select NVFP4 instead of MXFP8 for forward, dX and dW.
Execute both local paths to match stochastic draw consumption, including
on the all-MX projection reference. This eager graph is diagnostic only.
"""

import argparse
import json
from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from . import direct_scale_duration as study
from . import save_projection_states as saved
from .eden_gradient_split import split_vjp
from .train_dense_situ import _clip_masters, digest, make_training_step

ARMS = ("000", "001", "010", "011", "100", "101", "110", "111")
ROLES = ("q", "k", "v", "o", "gate", "up", "down")


class Crossover(study.train.Projection):
    arm = "000"

    def __init__(self, layer, mode, stack, compact_o, tokens):
        super().__init__(layer, "mx", stack, compact_o, tokens)

    def forward(self, x):
        def mx(x, w):
            return study.train.mxfp8_linear(
                x, w, autotune=False, dynamic_config=self.f, backward_config=self.b
            )

        nv = partial(study.probe.projection, mode="base", reserve=False)
        if not self.training:
            if self.mode == "fixed":
                return nv(x.contiguous(), self.weight)
            return super().forward(x)
        f, dx, dw = self.arm
        a, b = (nv, mx) if f == "1" else (mx, nv)
        return split_vjp(a, b, (x.contiguous(), self.weight), dx != f, dw != f)


def model_for(args, seed, ids):
    # Reuse the exact decoder configuration hook without starting its loop.
    class Ready(Exception):
        pass

    def intercept(*a, **kw):
        nonlocal model, forward, meta
        _, model, forward, meta = make_training_step(*a, **kw)
        raise Ready

    model = forward = meta = None
    with (
        patch.object(study.train, "Projection", Crossover),
        patch.object(study.train, "make_training_step", intercept),
    ):
        try:
            study.train.run(args, seed, ids)
        except Ready:
            pass
    if model is None or sum(isinstance(m, Crossover) for m in model.modules()) != 12:
        raise ValueError("Expected all 12 attention projections")
    return model, forward, meta


def restore(root, mode, seed, step, model, meta):
    proof = json.loads((root / f"{mode}-{seed}.json").read_text())
    if (
        any(step == 0 for step, _ in proof["changed"])
        or proof["checks"] != 31
        or proof["source"] != sha256(Path(saved.__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("Unverified trajectory")
    state = torch.load(
        root / f"{mode}-{seed}-{step}.pt", map_location="cpu", weights_only=True
    )
    expected = {
        "seed": seed,
        "step": step,
        "arm": mode,
        "board": saved.board(),
        "source": study.source(),
        "init_hash": meta["init_hash"],
        "tokens_hash": meta["tokens_hash"],
        "names": [n for n, _ in model.named_parameters()],
    }
    if (
        any(state[k] != v for k, v in expected.items())
        or digest(state["masters"]) != state["master_hash"]
    ):
        raise ValueError("Unmatched snapshot")
    state["masters"] = [p.cuda() for p in state["masters"]]
    with torch.no_grad():
        torch._foreach_copy_(list(model.parameters()), state["masters"])
    if digest(model.parameters()) != state["bf16_hash"]:
        raise ValueError("Different visible weights")
    return state


@torch.no_grad()
def check_restored(root, state, model, forward, ids):
    # Non-deterministic training can diverge from the frozen control.
    # Require exact readouts on the newly captured trajectory itself.
    mode, seed = state["arm"], state["seed"]
    current = json.loads(study.path(root, mode, seed).read_text())
    study.checked(
        current,
        study.NAME,
        "muon",
        study.arm(mode),
        seed,
        steps=study.STEPS,
        mlp_arm="fixed",
    )
    row = current["records"][state["step"] // 100]
    model.eval()
    for label in ("native", "common"):
        for module in model.modules():
            if isinstance(module, Crossover):
                module.mode = study.arm(mode) if label == "native" else "bf16"
            elif isinstance(module, study.train.StackSiTU):
                module.mode = "fixed" if label == "native" else "bf16"
        loss, acc = torch.stack(
            [torch.stack(forward(t)) for t in ids[study.STEPS :]]
        ).mean(0)
        actual = {"loss": float(loss), "accuracy": float(acc)}
        if row[label] != actual:
            raise ValueError(("Restored scores differ", label, actual, row[label]))
    for module in model.modules():
        if isinstance(module, study.train.StackSiTU):
            module.mode = "fixed"
    model.train()
    return {k: row[k] for k in ("native", "common")}


@torch.no_grad()
def update(model, state):
    masters = [p.clone().requires_grad_() for p in state["masters"]]
    opt = study.train.HiddenMuon(model, masters)
    opt.muon.load_state_dict(deepcopy(state["muon"]))
    opt.adam.load_state_dict(deepcopy(state["adam"]))
    group = opt.muon.param_groups[0]
    if not group["nesterov"] or group["ns_steps"] != 5 or group["momentum"] != 0.95:
        raise ValueError("Muon recipe changed")
    for p, w in zip(model.parameters(), masters, strict=True):
        w.grad = p.grad.float()
    total = _clip_masters(masters, 1.0)
    views = iter(opt.slices)
    rows = {}
    for name, master, before, p in zip(
        state["names"], masters, state["masters"], model.parameters(), strict=True
    ):
        if not name.startswith("layers.") or master.ndim != 2:
            continue
        key = name.split(".")[-2]
        labels = {
            "qkv_proj": "q k v",
            "out_proj": "o",
            "gate_up_proj": "gate up",
            "down_proj": "down",
        }[key].split()
        own, parts = next(views)
        if own is not master or len(parts) != len(labels):
            raise ValueError("Wrong logical Muon split")
        for label, w, old, grad, clip in zip(
            labels,
            parts,
            before.chunk(len(parts)),
            p.grad.chunk(len(parts)),
            master.grad.chunk(len(parts)),
            strict=True,
        ):
            rows[int(name.split(".")[1]), label] = (w, old, grad.float(), clip)
    if len(rows) != 42 or next(views, None) is not None:
        raise ValueError("Missing logical matrices")
    opt.step()
    result = {}
    checks = []
    for k, (w, old, raw, clip) in rows.items():
        buf = opt.muon.state[w]["momentum_buffer"]
        nest = clip.lerp(buf, group["momentum"])

        def ns(a, count):
            return _zeropower_via_newtonschulz(
                a, group["ns_coefficients"], count, group["eps"]
            )

        polar = ns(nest, 5)
        lr = _adjust_lr(group["lr"], group["adjust_lr_fn"], w.shape)
        predicted = old.mul(1 - group["lr"] * group["weight_decay"]).add_(
            polar, alpha=-lr
        )
        checks.append((w == predicted).all())
        result[k] = {
            "raw": raw,
            "clip": clip,
            "momentum": buf,
            "nesterov": nest,
            "ns3": ns(nest, 3),
            "ns5": polar,
            "plain5": ns(buf, 5),
            "master": w - old,
            "visible": w.bfloat16().float() - old.bfloat16().float(),
        }
    if not torch.stack(checks).all():
        raise ValueError(
            "Reconstructed Newton-Schulz update differs from torch.optim.Muon"
        )
    return result, float(total)


def execute(model, forward, state, tokens, arm, rng):
    if arm not in ARMS:
        raise ValueError(arm)
    for m in model.modules():
        if isinstance(m, Crossover):
            m.arm = arm
    model.zero_grad(set_to_none=True)
    torch.cuda.set_rng_state(rng)
    loss, _ = forward(tokens)
    loss.backward()
    after = torch.cuda.get_rng_state()
    values, norm = update(model, state)
    return values, float(loss), norm, after


@torch.no_grad()
def compare(ref, values):
    # Sum squared error and norms across actual elements within each matrix.
    stats = []
    keys = []
    for key, stages in ref.items():
        for stage, v in stages.items():
            a, b = v.float().flatten(), values[key][stage].float().flatten()
            stats.append(
                torch.stack([(a - b).norm(), a.norm(), b.norm(), torch.dot(a, b)])
            )
            keys.append((*key, stage))
    tensor = torch.stack(stats).double()
    if not torch.isfinite(tensor).all() or not (tensor[:, 1:3] > 0).all():
        raise ValueError("Degenerate diagnostic")
    return [(*k, *s) for k, s in zip(keys, tensor.cpu().tolist(), strict=True)]


def probe(model, forward, state, ids):
    rows = []
    prev = None
    rng = state["rng"]
    for offset in range(4):
        t = ids[state["step"] + offset]
        ref, loss, norm, end = execute(model, forward, state, t, "000", rng)
        if torch.equal(end, rng):
            raise ValueError("RNG was frozen")
        if offset == 0:
            repeated, cost, scale, out = execute(model, forward, state, t, "000", rng)
            if (
                (loss, norm) != (cost, scale)
                or not torch.equal(end, out)
                or any(row[3] for row in compare(ref, repeated))
            ):
                raise ValueError("Repeated MXFP8 probe changed")
            del repeated
        if prev is not None:
            rows.append((offset, "batch", loss, norm, compare(prev, ref)))
        prev = ref
        losses = {"0": loss}
        for arm in (*ARMS[1:], "round"):
            values, cost, scale, out = execute(
                model,
                forward,
                state,
                t,
                "000" if arm == "round" else arm,
                end if arm == "round" else rng,
            )
            if arm != "round" and not torch.equal(out, end):
                raise ValueError("Draw sequence mismatch")
            if losses.setdefault(arm[0] if arm != "round" else "0", cost) != cost:
                raise ValueError("Changing derivative changed the forward loss")
            diffs = compare(ref, values)
            if arm == "001" and any(
                err != 0
                for _, role, stage, err, *_ in diffs
                if stage == "raw" and role in ("gate", "up", "down")
            ):
                raise ValueError("A local weight gradient changed an upstream gradient")
            rows.append((offset, arm, cost, scale, diffs))
        # Hold the random draws fixed across the four consecutive batch probes.
    return rows


def run(root, seed, tokens):
    args, ids = saved.parameters(root, "mx", tokens)
    model, forward, meta = model_for(args, seed, ids)
    for mode in ("mx", "base"):
        for step in saved.STEPS:
            path = root / f"probe-{mode}-{seed}-{step}.json"
            if path.exists():
                raise FileExistsError(path)
            state = restore(root, mode, seed, step, model, meta)
            checked = check_restored(root, state, model, forward, ids)
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = False
            try:
                rows = probe(model, forward, state, ids)
            finally:
                torch.use_deterministic_algorithms(False)
            if digest(model.parameters()) != state["bf16_hash"]:
                raise ValueError("Changed snapshot")
            record = {
                "probe": sha256(Path(__file__).read_bytes()).hexdigest(),
                "seed": seed,
                "step": step,
                "origin": mode,
                "state": state["master_hash"],
                "checked": checked,
                "rows": rows,
            }
            with path.open("x") as f:
                json.dump(record, f, allow_nan=False)
            print("PROBED", mode, seed, step, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", required=True, type=int, choices=study.SEEDS)
    p.add_argument("--tokens", type=Path, default=saved.TOKENS)
    a = p.parse_args()
    with saved.recipe():
        run(a.root, a.seed, a.tokens)
