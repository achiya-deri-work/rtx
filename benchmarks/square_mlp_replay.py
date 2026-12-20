"""Replay a trained snapshot under directional and shared MXFP8 scaling."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import rtx
from benchmarks.packed_training_memory import Stack, geometry
from benchmarks.square_mlp import roundtrip, square_ste
from benchmarks.train_packed_imagenette import optimizer
from benchmarks.train_packed_stack import data


@torch.no_grad()
def compare(ref, test):
    """Joint relative L2 and cosine, keeping small update differences in FP32."""
    terms = []
    for a, b in zip(ref, test, strict=True):
        a, b = a.float(), b.float()
        terms.append(torch.stack((a.square().sum(), b.square().sum(), (a - b).square().sum())))
    aa, bb, dd = torch.stack(terms).double().sum(0).tolist()
    return {"relative": (dd / aa) ** 0.5, "cosine": (aa + bb - dd) / (2 * (aa * bb) ** 0.5)}


@torch.no_grad()
def packing(z):
    values = {mode: roundtrip(z, mode) for mode in ("row", "column", "square")}
    square = values["square"]
    out = {"elements": z.numel(), "max": z.abs().max().item()}
    for mode, v in values.items():
        if mode != "square" and not torch.equal(roundtrip(square, mode), square):
            raise AssertionError(f"directional repacking changed decoded square values ({mode})")
        out[mode] = {
            "relative": compare([z], [v])["relative"],
            "changed_vs_square": (v != square).sum().item(),
            "lost_to_zero": ((v != 0) & (square == 0)).sum().item(),
            "zeroed": ((z != 0) & (v == 0)).sum().item(),
        }
    return out


def local(block, x, dy):
    """Fix the residual and upstream derivative for all three MLP evaluations."""
    x = x.detach().requires_grad_()
    w = block.mid.weight
    gu, down = (
        block.up.weight.bfloat16().detach().requires_grad_(),
        block.down.weight.bfloat16().detach().requires_grad_(),
    )
    result = {}
    for mode in ("bf16", "directional", "square"):
        z = block.mid(x.float()).bfloat16()
        if mode == "bf16":
            stats = packing(z)
            gate, up = F.linear(z, gu).float().chunk(2, -1)
            y = F.linear((F.silu(gate) * up).bfloat16(), down)
            del gate, up
        else:
            y = rtx.mxfp8_mlp(square_ste(z) if mode == "square" else z, gu, down, backward_state="recompute")
        dx, dw, dgu, dd = torch.autograd.grad(y, (x, w, gu, down), dy)
        dg, du = dgu.chunk(2)
        result[mode] = {"out": y.detach(), "dx": dx, "dnorm": dw, "dgate": dg, "dup": du, "ddown": dd}
    out = {"pack": stats}
    for a, b in (("bf16", "directional"), ("bf16", "square"), ("directional", "square")):
        out[f"{b}_vs_{a}"] = {k: compare([t], [result[b][k]]) for k, t in result[a].items()}
    return out


def layers(model, batch):
    call = model.call
    captures = []

    def tapped(block, x, cu, s, c, mode):
        y, mid = call(block, x, cu, s, c, mode, True)
        y.retain_grad()
        captures.append((block, mid.detach(), y))
        return y

    model.call = tapped
    model(batch, "recompute")[0].backward()
    model.call = call
    model.zero_grad(set_to_none=True)
    return [local(block, mid, y.grad) for block, mid, y in captures]


def replay(model, batch, state, initial):
    params = list(model.parameters())
    reference = {}
    bf16 = {}
    report = {}
    for name, mode in (
        ("bf16", "bf16"),
        ("directional", "recompute"),
        ("repeat", "recompute"),
        ("row", "row_probe"),
        ("square", "square_probe"),
    ):
        with torch.no_grad():
            torch._foreach_copy_(params, initial)
        # Recreate the same moments and step counter on GPU from immutable CPU state.
        lr = state["opt"]["param_groups"][0]["lr"].cuda()
        opt = optimizer(model, lr)
        opt.load_state_dict(state["opt"])
        for group in opt.param_groups:
            group["lr"] = lr
        loss, logits = model(batch, mode)
        loss.backward()
        row = {"loss": loss.item()}

        def record(key, values, name=name, row=row):
            if name == "bf16":
                bf16[key] = [t.detach().clone() for t in values]
                return
            row[key + "_vs_bf16"] = compare(bf16[key], values)
            if name == "directional":
                reference[key] = [t.detach().clone() for t in values]
            else:
                row[key] = compare(reference[key], values)

        record("logits", [logits])
        record("grads", [p.grad for p in params])
        row["norm"] = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True).item()
        record("clipped", [p.grad for p in params])
        opt.step()
        with torch.no_grad():
            record("updates", torch._foreach_sub(params, initial))
            norms = [b.mid.weight for b in model.blocks]
            for key in ("exp_avg", "exp_avg_sq"):
                record(key + "_norm", [opt.state[p][key] for p in norms])
            record("visible_gate", [b.up.weight[:32].bfloat16() for b in model.blocks])
        opt.zero_grad(set_to_none=True)
        del opt
        report[name] = row
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("vit", "lm"))
    p.add_argument("data", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batches", type=int, default=6)
    p.add_argument("--seed", type=int, default=923)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    geom = geometry(args.task, 8192 if args.task == "lm" else 16384)
    _, val, corpus = data(args, geom)
    model = Stack(geom).cuda()
    state = torch.load(args.snapshot, weights_only=True, map_location="cpu", mmap=True)
    model.load_state_dict(state["model"])
    initial = [t.detach().clone() for t in model.parameters()]
    report = {
        "corpus": corpus,
        "torch": str(torch.__version__),
        "batches": [],
        "step": int(next(iter(state["opt"]["state"].values()))["step"]),
        "lr": float(state["opt"]["param_groups"][0]["lr"]),
    }
    batches = val()
    for i in range(args.batches):
        batch = next(batches)[0]
        if i == 0:
            report["layers"] = layers(model, batch)
            print("layers", len(report["layers"]))
            args.output.write_text(json.dumps(report, allow_nan=False))
        result = replay(model, batch, state, initial)
        print(i, result["square"])
        report["batches"].append(result)
        args.output.write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
