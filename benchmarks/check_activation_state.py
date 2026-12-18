"""Compare prologue storage on the same independent AdamW steps of a trained ByteLM."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.evaluate_byte_attention import holdout_offsets
from benchmarks._activation_storage import set_storage
from benchmarks.train_byte_attention import ByteLM, examples
from benchmarks.train_decoder import _sha256
from rtx._qk_mxfp8_square import square_prologue


class _DenseDerivative(torch.autograd.Function):
    """Same quantized forward values, but evaluate the VJP at the original input."""
    @staticmethod
    def forward(ctx, dense, quantized):
        return quantized

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def qk_hooks(model):
    # Keep Block.forward's BF16 FlashAttention, V, projections and FFN unchanged.
    options = dict(mode="bf16")

    def apply(layer, inputs, dense):
        mode = options["mode"]
        if mode.startswith(("bf16", "gelu")):
            return dense
        q, k, sin, cos = inputs
        control = mode.endswith("_dense_vjp")
        with torch.set_grad_enabled(torch.is_grad_enabled() and not control):
            if mode.startswith("square"):
                packed = square_prologue(layer, q, k, sin, cos, options["cu"], model.bound, schedule=8)
            else:
                packed = dense
            decoded = tuple(t.dequantize(torch.bfloat16) for t in packed)
        if control:
            return tuple(_DenseDerivative.apply(a, b) for a, b in zip(dense, decoded))
        return decoded

    for block in model.blocks:
        block.qk.register_forward_hook(apply)

    def select(mode, cu):
        options.update(mode=mode, cu=cu)
        for block in model.blocks:
            block.qk.output_format = "mxfp8" if mode == "row" else "dense"

    return select


def group(name):
    if ".qk." in name:
        return "affine" if "rmsnorm_weight" in name else "gain"
    if ".qkv." in name:
        return "qkv"
    if ".down." in name:
        return "down"
    return "other"


def snapshot(model, initial):
    return ([p.grad.detach() for p in model.parameters()],
            [p.detach() - x for p, x in zip(model.parameters(), initial)])


@torch.no_grad()
def compare(names, ref, trial):
    # Norm each parameter, then combine squared norms in FP64. No per-tensor percentage averaging.
    result = {}
    for kind, a, b in zip(("gradient", "update"), ref, trial):
        diff = torch._foreach_sub(b, a)
        values = torch.stack([torch.stack(torch._foreach_norm(t)) for t in (a, b, diff)]
                             + [torch.stack(torch._foreach_norm(diff, float("inf")))]).double().cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(kind)
        summary = {}
        for label in ("all", *sorted(set(names))):
            idx = [i for i, name in enumerate(names) if label == "all" or name == label]
            r, c, e = np.linalg.norm(values[:3, idx], axis=1)
            summary[label] = dict(reference_l2=r, error_l2=e, max_abs=values[3, idx].max(),
                                  relative=e / max(r, 1e-20),
                                  cosine=(r*r+c*c-e*e) / max(2*r*c, 1e-40))
        result[kind] = summary
    return result


def optimizer_for(params, lr):
    return torch.optim.AdamW([dict(params=[p for p in params if p.ndim == 2], weight_decay=.1),
                              dict(params=[p for p in params if p.ndim != 2], weight_decay=0.)],
                             lr=lr, betas=(.9, .95), fused=True)


def run(args):
    torch.use_deterministic_algorithms(True)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    cfg = state["config"]
    if (cfg["precision"] != "bf16" or state["step"] != cfg["steps"]
            or cfg["corpus_sha256"] != _sha256(args.corpus)):
        raise ValueError("Expected the completed BF16 model and its original corpus")
    data = np.load(args.corpus, mmap_mode="r")
    offsets = holdout_offsets(data, [cfg], args.windows, args.seed)
    model = ByteLM(cfg["task"], False, cfg["layers"], cfg["bound"], cfg["head_dim"])
    model.load_state_dict(state["model"])
    model.cuda()
    names = [group(name) for name, _ in model.named_parameters()]
    params = list(model.parameters())
    opt = optimizer_for(params, cfg["lr"])
    opt.load_state_dict(state["optimizer"])
    if any(int(opt.state[p]["step"]) != cfg["steps"] for p in params):
        raise ValueError("Inconsistent AdamW step")
    buffers = params + [opt.state[p][key] for p in params for key in ("exp_avg", "exp_avg_sq", "step")]
    saved = [v.detach().clone() for v in buffers]
    initial = saved[:len(params)]
    select = qk_hooks(model)
    meta = dict(task=cfg["task"], step=state["step"], lr=opt.param_groups[0]["lr"],
                parameters=cfg["parameters"], tokens=cfg["tokens"], bound=cfg["bound"],
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), seed=args.seed,
                checkpoint_sha256=_sha256(args.checkpoint), corpus_sha256=cfg["corpus_sha256"],
                script_sha256=_sha256(Path(__file__)), offsets=offsets)
    print(json.dumps(meta), flush=True)
    rows = []
    for i, offset in enumerate(offsets):
        batch = examples(data[offset:offset+cfg["tokens"]], cfg["bound"],
                         mlm=cfg["task"] == "bidi", seed=args.seed+i+1, rate=.15)
        ids, labels, pos, cu = (x.cuda() for x in batch)
        row = dict(offset=offset, targets=int((labels != -100).sum()),
                   sha256=hashlib.sha256(b"".join(x.numpy().tobytes() for x in batch)).hexdigest())
        for mode in ("bf16", "bf16_repeat", "row", "square_dense_vjp", "square", "gelu_saved", "gelu_both"):
            with torch.no_grad():
                torch._foreach_copy_(buffers, saved)
            select(mode, cu)
            set_storage(model, "gelu", mode.split("_")[1] if mode.startswith("gelu") else "bf16")
            opt.zero_grad(set_to_none=True)
            logits = model(ids, pos, cu)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
            opt.step()
            stats = dict(bits=loss.item()/math.log(2), unclipped_norm=norm.item())
            if not math.isfinite(stats["bits"] + stats["unclipped_norm"]):
                raise FloatingPointError(mode)
            values = snapshot(model, initial)
            if mode == "bf16":
                ref = values
                reference_logits = logits.detach()
            else:
                stats.update(compare(names, ref, values))
            if mode in ("bf16_repeat", "gelu_saved") and not torch.equal(logits.detach(), reference_logits):
                raise RuntimeError("BF16 forward changed")
            if mode == "square_dense_vjp":
                control, control_logits = values, logits.detach()
            if mode == "square":
                if not torch.equal(logits.detach(), control_logits):
                    raise RuntimeError("Backward-only comparison had different forward logits")
                stats["backward_only"] = compare(names, control, values)
            row[mode] = stats
        rows.append(row)
        print(i+1, {m: round(row[m]["update"]["all"]["relative"], 6)
                    for m in ("bf16_repeat", "row", "square_dense_vjp", "square")},
              "backward_only", row["square"]["backward_only"]["update"]["all"]["relative"], flush=True)
        args.output.write_text(json.dumps(dict(meta=meta, rows=rows), allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--windows", type=int, default=32)
    p.add_argument("--seed", type=int, default=71532)
    run(p.parse_args())
