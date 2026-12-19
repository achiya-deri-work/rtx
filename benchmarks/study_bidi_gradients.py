"""Local numerical ablations and end-to-end AdamW replay for the paired byte study."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.study_bidi_numerics import assign, attention, quantize, restore
from benchmarks.train_decoder import _atomic_json, _sha256


def sums(x, ref):
    a, b = x.float().flatten(), ref.float().flatten()
    return torch.stack(((a - b).square().sum(), b.square().sum(), a.square().sum(), a @ b))


def relative(values):
    err, ref, magnitude, dot = values.double().unbind(-1)
    return torch.stack(
        ((err / ref.clamp_min(1e-60)).sqrt(), dot / (ref * magnitude).clamp_min(1e-120).sqrt()), -1
    )


def pv_round(p):
    return (p * 256.0).to(torch.float8_e4m3fn).float() / 256.0


def gradient_variants(q, k, v, o, dy):
    """Short-lived per-head oracle only. No dense probabilities enter production."""
    scale = q.size(-1) ** -0.5
    mq, mk, mv, md = map(quantize, (q, k, v, dy))
    scores = (q @ k.mT) * scale
    logits = (mq @ mk.mT) * scale
    p, mp = scores.softmax(-1), logits.softmax(-1)
    dp = dy @ v.mT
    mdp = md @ mv.mT

    def products(ds, query, key, prob, grad):
        return (ds @ key * scale, ds.mT @ query * scale, prob.mT @ grad)

    ref = products(p * (dp - (p * dp).sum(-1, keepdim=True)), q, k, p, dy)
    delta = (o * md).sum(-1, keepdim=True)
    ds = mp * (mdp - delta)
    rounded = quantize(ds)
    target = (mp * mdp).sum(-1, keepdim=True)
    rounded_p = pv_round(mp)
    current = products(rounded, mq, mk, rounded_p, md)
    variants = {
        "current": current,
        "wide_ds": products(ds.bfloat16().float(), mq, mk, rounded_p, md),
        "matched_delta": products(quantize(mp * (mdp - target)), mq, mk, rounded_p, md),
        "wide_do_dp": products(quantize(mp * (dp - (o * dy).sum(-1, keepdim=True))), mq, mk, rounded_p, dy),
        "wide_do": products(
            quantize(mp * ((dy @ mv.mT) - (o * dy).sum(-1, keepdim=True))), mq, mk, rounded_p, dy
        ),
        "wide_p_dv": (*current[:2], mp.mT @ md),
        "wide_k_matched": products(
            qk_ds(mq, k, mdp, scale), mq, k, pv_round((mq @ k.mT * scale).softmax(-1)), md
        ),
        "wide_qk_matched": products(
            quantize(p * (mdp - (p * mdp).sum(-1, keepdim=True))), q, k, pv_round(p), md
        ),
    }
    peaks = scores.topk(2, dim=-1).values
    mass = rounded.abs().sum().clamp_min(1.0e-25)
    diagnostics = {
        "entropy": -(p * p.clamp_min(1.0e-35).log()).sum(-1).mean(),
        "top_gap": (peaks[..., 0] - peaks[..., 1]).mean(),
        "argmax_change": (scores.argmax(-1) != logits.argmax(-1)).float().mean(),
        "dv_p_mass_flushed": mp.masked_fill(rounded_p != 0, 0.0).sum(-1).mean(),
        "ds_mass_flushed": ds.masked_fill(rounded != 0, 0.0).abs().sum() / mass,
        "row_imbalance": rounded.sum(-1).abs().sum() / mass,
        "k_error_rms": ((mq @ (mk - k).mT) * scale).square().mean().sqrt(),
        "q_error_rms": (((mq - q) @ k.mT) * scale).square().mean().sqrt(),
    }
    return ref, variants, diagnostics


def qk_ds(q, k, dp, scale):
    p = (q @ k.mT * scale).softmax(-1)
    return quantize(p * (dp - (p * dp).sum(-1, keepdim=True)))


def local(model, batch, layers, spans):
    ids, labels, pos, cu = [t.cuda() for t in batch]
    assign(model, "panels")
    for i in layers:
        model.blocks[i].record = True
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(ids, pos, cu), labels).backward()
    result = []
    for i in layers:
        block = model.blocks[i]
        q, k, v, out = block.tape
        dy = out.grad
        with torch.enable_grad():
            leaves = [x.detach().requires_grad_() for x in (q, k, v)]
            native = torch.autograd.grad(attention("panels", *leaves, cu, model.bound), leaves, dy)
        with torch.no_grad():
            for start, end in spans:
                raw, stats = {}, {}
                for h in range(0, 8, 2):

                    def chunk(t, start=start, end=end, h=h):
                        return t[start:end, h : h + 2].transpose(0, 1).float().contiguous()

                    ref, variants, metrics = gradient_variants(*map(chunk, (q, k, v, out, dy)))
                    variants["native"] = tuple(map(chunk, native))
                    for name, grads in variants.items():
                        value = torch.stack([sums(x, y) for x, y in zip(grads, ref, strict=True)])
                        raw[name] = raw.get(name, 0) + value
                    control = torch.stack(
                        [sums(x, y) for x, y in zip(variants["native"], variants["current"], strict=True)]
                    )
                    raw["oracle_check"] = raw.get("oracle_check", 0) + control
                    for name, value in metrics.items():
                        stats[name] = stats.get(name, 0) + value / 4
                record = {
                    "layer": i,
                    "start": start,
                    "length": end - start,
                    "diagnostics": {k: float(v) for k, v in stats.items()},
                    "errors": {k: relative(v).tolist() for k, v in raw.items()},
                }
                result.append(record)
                print(i, end - start, [round(r[0], 4) for r in record["errors"]["oracle_check"]], flush=True)
        del block.tape
        block.record = False
    return result


def optimizer(model, saved):
    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if (p.ndim == 2) == dec]} for dec in (True, False)],
        lr=0.0004,
        betas=(0.9, 0.95),
        fused=True,
    )
    opt.load_state_dict(saved)
    return opt


def step(model, saved, batch, policy, initial):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(initial[name])
    opt = optimizer(model, saved)
    assign(model, policy)
    ids, labels, pos, cu = [t.cuda() for t in batch]
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(ids, pos, cu), labels)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return {"bits": loss.item() / math.log(2), "norm": norm.item()}, {
        name: (
            p.grad.detach().clone(),
            p.detach() - initial[name],
            opt.state[p]["exp_avg"],
            opt.state[p]["exp_avg_sq"],
        )
        for name, p in model.named_parameters()
    }


def differences(actual, ref, ratio):
    by_group = {}
    for name, values in actual.items():
        targets = ref[name]
        v = torch.stack(
            [sums(values[0] * ratio, targets[0]), *[sums(a, b) for a, b in zip(values, targets, strict=True)]]
        )
        group = name.partition("blocks.")[2].partition(".")[2] or name
        for key in ("total", group):
            by_group[key] = by_group.get(key, 0) + v
    return dict(zip(by_group, relative(torch.stack(list(by_group.values()))).tolist(), strict=True))


def updates(model, state, batches, policies):
    # CPU optimizer state is copied into new CUDA tensors at every load.
    saved = state["optimizer"]
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    result = []
    for batch in batches:
        base, ref = step(model, saved, batch, "bf16", initial)
        row = {"bf16": base}
        input_state = None
        for name, policy in policies.items():
            info, actual = step(model, saved, batch, policy, initial)
            ratio = max(1.0, info["norm"] + 1.0e-6) / max(1.0, base["norm"] + 1.0e-6)
            row[name] = dict(**info, errors=differences(actual, ref, ratio))
            if name == "projected_input":
                input_state = actual
            if name == "projected_output" and input_state is not None:
                # Same loss, parameters, masks and moments. Compare the two
                # updates directly, since distances to BF16 need not add.
                if info["bits"] != row["projected_input"]["bits"]:
                    raise AssertionError("changing saved state changed the forward")
                ratio = max(1.0, info["norm"] + 1.0e-6) / max(1.0, row["projected_input"]["norm"] + 1.0e-6)
                row[name]["vs_input"] = differences(actual, input_state, ratio)
                input_state = None
            del actual
        print({k: round(v["bits"], 6) for k, v in row.items()}, flush=True)
        result.append(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--gain", action="store_true", help="compare both fitted gain policies")
    p.add_argument("--wide", type=int, nargs="*", default=[])
    args = p.parse_args()
    if not 0 <= args.updates <= 16:
        p.error("use at most the 16 diagnostic windows")
    model, state, batches = restore(args.checkpoint, args.corpus)
    report = {
        "meta": state["meta"],
        "arm": state["arm"],
        "checkpoint": _sha256(args.checkpoint),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
    }
    report["schema"] = {
        "metrics": ["relative_l2", "cosine"],
        "local": ["dq", "dk", "dv"],
        "updates": ["unclipped_grad", "clipped_grad", "update", "first_moment", "second_moment"],
    }
    report["local"] = []
    for index, lengths in ((128, (1024, 4096)), (132, (2048,)), (141, (512,))):
        cu = batches[index][-1].tolist()
        choices = [(a, b) for a, b in itertools.pairwise(cu) if b - a >= 512]
        group = [min(choices, key=lambda r: abs(r[1] - r[0] - n)) for n in lengths]
        records = local(model, batches[index], (0, 5, 11, 17), group)
        for record in records:
            record["window"] = index
            if max(v[0] for v in record["errors"]["oracle_check"]) > 0.005:
                raise AssertionError("native backward disagrees with decoded reference")
        report["local"].extend(records)
        _atomic_json(args.output, report)
    policies = {p: p for p in ("panels", "projected_input", "projected_output")}
    if args.gain:
        policies = {p: p for p in ("panels", "gain_k", "gain_qk")}
    if args.wide:
        policies["selective"] = ["bf16" if i in args.wide else "panels" for i in range(len(model.blocks))]
    report["wide"] = args.wide
    report["updates"] = updates(model, state, batches[128 : 128 + args.updates], policies)
    _atomic_json(args.output, report)


if __name__ == "__main__":
    main()
