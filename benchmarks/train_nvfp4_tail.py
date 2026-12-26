"""Matched short Muon pilots for late-block projection and residual policies."""

import argparse
import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from . import eden_matrix
from . import grouped_projection_muon as grouped
from . import muon_projection_replay as replay
from . import nvfp4_tail as tail
from .save_projection_states import TOKENS, board
from .train_dense_situ import digest

OUT = Path("docs/nvfp4_goal/tail")
LR = 3e-4
START = 1e-6
P = tail.Policy
POLICIES = {
    "pre": P(),
    **{
        f"{fmt}_{roles}{n}": P(roles, fmt, n)
        for fmt in ("mx", "bf16")
        for n in (1, 2, 3, 4)
        for roles in ("v", "o", "d", "od", "vod")
    },
    "unit": P(branch="unit"),
    "sandwich": P(branch="sandwich"),
    "scale": P(branch="scale"),
    "fp32": P(fp32=True),
    "strong": P(output="strong"),
    "tiny": P(output="tiny"),
    "scale32": P(branch="scale", fp32=True),
    "sandwich32": P(branch="sandwich", fp32=True),
    "strong32": P(output="strong", fp32=True),
    **{
        f"{fmt}_sandwich32": P("vod", fmt, 4, "sandwich", True)
        for fmt in ("mx", "bf16")
    },
}
SCREEN = (
    "pre",
    "mx_vod4",
    "bf16_vod4",
    "sandwich",
    "scale",
    "fp32",
    "strong",
    "tiny",
    "unit",
    "scale32",
    "sandwich32",
    "strong32",
    "mx_sandwich32",
    "bf16_sandwich32",
    *(f"{f}_{r}4" for r in ("od", "d", "o", "v") for f in ("mx", "bf16")),
    *(f"{f}_vod{n}" for n in (1, 2, 3) for f in ("mx", "bf16")),
)


def source():
    h = sha256(eden_matrix.recipe_id().encode())
    for file in (
        __file__,
        tail.__file__,
        grouped.__file__,
        replay.__file__,
        tail.base.__file__,
        Path(__file__).with_name("muon_mixed_forward.py"),
    ):
        h.update(Path(file).read_bytes())
    return h.hexdigest()


def lr(i, warm):
    return LR if i >= warm else START + (LR - START) * (i - 1) / (warm - 1)


def optimizer(model, masters):
    opt = grouped.GroupedHiddenMuon(model, masters)
    decay = []
    no_decay = []
    for (name, p), w in zip(model.named_parameters(), masters, strict=True):
        if p.ndim == 1:
            no_decay.append(w)
        elif not name.startswith("layers."):
            decay.append(w)
    if (
        len(opt.slices) != 4 * len(model.layers)
        or len(decay) != 1
        or sum(len(v) for _, v in opt.slices) != 7 * len(model.layers)
    ):
        raise ValueError(
            "Expected seven logical Muon matrices per block and tied embeddings"
        )
    opt.adam = torch.optim.AdamW(
        [
            {"params": no_decay, "weight_decay": 0.0},
            {"params": decay, "weight_decay": 0.1},
        ],
        lr=LR,
        betas=(0.9, 0.95),
        fused=True,
        capturable=True,
    )
    return opt


def metrics(model, t):
    logits = model(t[:, :-1].contiguous()).float().flatten(0, 1)
    labels = t[:, 1:].reshape(-1)
    return F.cross_entropy(logits, labels), (logits.argmax(1) == labels).float().mean()


@torch.no_grad()
def inspect(model, t):
    stats = []
    hooks = []

    def hook(mod, x, y):
        z = y.float()
        stats.append(torch.stack((z.square().mean().sqrt(), z.abs().amax())))

    for l in model.layers:
        for module in (l.post_attention_layernorm, l.post_feedforward_layernorm, l):
            hooks.append(module.register_forward_hook(hook))
    try:
        model(t[:, :-1].contiguous())
    finally:
        for h in hooks:
            h.remove()
    gain = [
        v.weight.detach()
        for b in model.layers
        for v in (b.post_attention_layernorm, b.post_feedforward_layernorm)
        if v.weight is not None
    ]
    result = {"rms_max": torch.stack(stats).view(-1, 3, 2).tolist()}
    if gain:
        g = torch.stack(gain).cpu()
        result["gains"] = torch.stack(
            [g.amin(1), g.median(1).values, g.amax(1), g.square().mean(1).sqrt()], 1
        ).tolist()
    return result


def train(a, name, seed, ids):
    p = POLICIES[name]
    model = tail.build(p, a.depth, seed)
    params = list(model.parameters())
    masters = [t.detach().float().clone().requires_grad_() for t in params]
    opt = optimizer(model, masters)
    warm = a.steps // 10
    records = []
    info = {
        "name": name,
        "seed": seed,
        "depth": a.depth,
        "steps": a.steps,
        "warm": warm,
        "lr": LR,
        "start": START,
        "policy": asdict(p),
        "sigma": p.sigma(a.depth),
        "board": board(),
        "source": source(),
        "tokens": digest([ids[: a.steps]]),
        "heldout": digest([ids[a.steps :]]),
        "matrices": digest(t for t in params if t.ndim == 2),
        "init": digest(params),
        "records": records,
        "torch": str(torch.__version__),
    }

    def backward(t):
        model.zero_grad(set_to_none=True)
        loss, acc = metrics(model, t)
        loss.backward()
        for v, w in zip(params, masters, strict=True):
            w.grad = v.grad.float()
        norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, foreach=True)
        return loss.detach(), acc, norm

    def update():
        opt.step()
        with torch.no_grad():
            torch._foreach_copy_(params, masters)

    def full(t):
        result = backward(t)
        update()
        return result

    def evaluate(t):
        return metrics(model, t)

    warm_step = replay.Replay(backward, ids[0], warmup=3)
    step = replay.Replay(full, ids[0], warmup=3)
    validations = [replay.Replay(evaluate, ids[0], warmup=2) for _ in range(2)]

    @torch.no_grad()
    def score(i, recent, start):
        model.eval()
        row = {"step": i, "lr": lr(max(i, 1), warm)}
        if recent:
            values = torch.stack(recent)
            if not values.isfinite().all():
                raise ValueError("Nonfinite training")
            row.update(
                train_loss=values[:, 0].mean().item(),
                train_acc=values[:, 1].mean().item(),
                grad_norm=values[:, 2].mean().item(),
                max_norm=values[:, 2].max().item(),
                clip_rate=(values[:, 2] > 1).float().mean().item(),
                seconds=time.monotonic() - start,
            )
        row.update(inspect(model, ids[a.steps]))
        for j, label in enumerate(("native", "common")):
            tail.common(model, bool(j))
            result = torch.stack(
                [torch.stack(validations[j](t)) for t in ids[a.steps :]]
            ).mean(0)
            if not torch.isfinite(result).all():
                raise ValueError("Nonfinite validation")
            row[label] = {"loss": result[0].item(), "accuracy": result[1].item()}
        tail.common(model, False)
        model.train()
        records.append(row)
        print(name, seed, i, row["native"], round(row.get("seconds", 0), 3), flush=True)

    torch.cuda.reset_peak_memory_stats()
    score(0, [], 0)
    recent = []
    start = time.monotonic()
    for i, t in enumerate(ids[: a.steps], 1):
        if i <= warm:
            for group in opt.muon.param_groups + opt.adam.param_groups:
                group["lr"] = lr(i, warm)
            values = warm_step(t)
            update()
        else:
            values = step(t)
        recent.append(torch.stack(values))
        if i % a.interval == 0:
            score(i, recent, start)
            recent = []
            start = time.monotonic()
    if any(v["step"].item() != a.steps for v in opt.adam.state.values()):
        raise ValueError("Lost or duplicated optimizer step")
    # Verify both captured validation graphs still read the current parameters.
    with torch.no_grad():
        model.eval()
        for j, label in enumerate(("native", "common")):
            tail.common(model, bool(j))
            expected = torch.stack(metrics(model, ids[-1]))
            got = torch.stack(validations[j](ids[-1]))
            if not got.equal(expected):
                raise ValueError(("Stale validation", label, got, expected))
    info.update(
        rng=digest([torch.cuda.get_rng_state()]),
        final=digest(params),
        peak=torch.cuda.max_memory_allocated(),
    )
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--arms", nargs="+", choices=POLICIES, default=SCREEN)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    if a.steps < 50 or a.steps % a.interval or a.steps % 10:
        raise ValueError("Expected complete reporting periods and 10% warmup")
    a.out.mkdir(exist_ok=True, parents=True)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = eden_matrix.make_ids(
            SimpleNamespace(batch=8, seq=512, steps=a.steps), TOKENS, False
        )
        for seed in a.seeds:
            for name in reversed(a.arms) if a.reverse else a.arms:
                path = a.out / f"{name}-{seed}.json"
                if path.exists():
                    r = json.loads(path.read_text())
                    if (
                        r["seed"],
                        r["name"],
                        r["steps"],
                        r["depth"],
                        r["source"],
                        r["board"],
                    ) != (seed, name, a.steps, a.depth, source(), board()):
                        raise ValueError("Incompatible existing run")
                    continue
                r = train(a, name, seed, ids)
                with path.open("x") as f:
                    json.dump(r, f, indent=2, allow_nan=False)
                    f.write("\n")


if __name__ == "__main__":
    main()
