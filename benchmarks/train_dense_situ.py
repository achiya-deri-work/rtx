"""Matched TinyStories byte LM training for SiTU or MXFP8 SwiGLU studies."""

import argparse
import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rtx.experimental_ms_eden_mlp import forward_config
from rtx.experimental_situ_eden import DelayedSiTU, SiTUSchedule, situ_eden
from rtx.fp4_mlp import nvfp4_mlp
from rtx.models import DecoderConfig, DecoderOnlyTransformer

SWIGLU_MODES = ("swiglu_recompute", "swiglu_bf16", "swiglu_mxfp8")


class Dense(nn.Module):
    def __init__(self, source, mode, schedule=None):
        super().__init__()
        self.source = source
        self.mode = mode
        self.schedule = schedule
        if mode not in SWIGLU_MODES:
            self.cfg = forward_config(
                source.down_proj.weight.shape[-1], four_over_six=True
            )

    def forward(self, x):
        if self.mode == "bf16":
            return self.source(x)
        gu, w = self.source.gate_up_proj.weight, self.source.down_proj.weight
        if self.mode == "swiglu_recompute":
            from rtx.mlp import mxfp8_mlp

            return mxfp8_mlp(x, gu, w, backward_state="recompute")
        if self.mode in SWIGLU_MODES:
            from rtx.experimental_mxfp8_glu import saved_swiglu

            return saved_swiglu(x, gu, w, state=self.mode.removeprefix("swiglu_"))
        if self.mode == "delayed":
            if not hasattr(self, "delayed"):
                self.delayed = DelayedSiTU(x, gu, w)
            return self.delayed(x, gu, w)
        if self.mode == "mx":
            return nvfp4_mlp(x, gu, w, config=self.cfg)
        return situ_eden(x, gu, w, square=False, schedule=self.schedule)


def digest(tensors):
    h = sha256()
    for t in tensors:
        h.update(
            t.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
        )
    return h.hexdigest()


def load_schedule(path, shape):
    matches = [
        row["config"]
        for row in json.loads(path.read_text())
        if tuple(row["shape"]) == shape
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one schedule for {shape} in {path}")
    return SiTUSchedule(**matches[0])


def _clip_masters(masters, threshold):
    if threshold is None:
        return torch.nn.utils.get_total_norm([m.grad for m in masters], foreach=True)
    return torch.nn.utils.clip_grad_norm_(masters, threshold, foreach=True)


def make_training_step(
    args, seed, ids, *, configure=None, optimizer_factory=None, grad_clip=1.0
):
    torch.manual_seed(seed)
    cfg = DecoderConfig(
        vocab_size=257,
        max_seq_len=args.seq,
        num_layers=getattr(args, "depth", 6),
        hidden_size=args.expert_width,
        intermediate_size=getattr(args, "intermediate", 1280),
        num_attention_heads=args.expert_width // getattr(args, "head_dim", 64),
        mlp_activation="silu" if args.mode in SWIGLU_MODES else "situ",
    )
    schedule = None
    if args.plans:
        schedule = load_schedule(
            args.plans, (args.batch * args.seq, cfg.hidden_size, cfg.intermediate_size)
        )
    if args.expert_plan:
        from rtx.experimental_situ_moe import SiTUExpertSchedule

        schedule = SiTUExpertSchedule(**json.loads(args.expert_plan.read_text()))
    model = DecoderOnlyTransformer(cfg, device="cuda")
    for layer in model.layers:
        if args.experts:
            from .train_situ_experts import Experts

            layer.mlp = Experts(
                args.mode,
                args.rotation_size,
                square_weights=args.square_weights,
                width=args.expert_width,
                count=args.expert_count,
            )
            if schedule is not None:
                n = args.batch * args.seq
                key = (
                    ids.device,
                    n,
                    n * 4 // args.expert_count,
                    0,
                    args.mode,
                    args.rotation_size,
                    args.square_weights,
                )
                layer.mlp._situ_plans[key] = schedule
        else:
            layer.mlp = Dense(layer.mlp, args.mode, schedule)
    if configure is not None:
        configure(model)
    params = list(model.parameters())
    masters = [t.detach().float().clone().requires_grad_() for t in params]
    opt = (
        torch.optim.AdamW(
            masters, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=True
        )
        if optimizer_factory is None
        else optimizer_factory(model, masters)
    )
    metadata = {
        "seed": seed,
        "mode": args.mode,
        "steps": args.steps,
        "seq": args.seq,
        "batch": args.batch,
        "params": sum(t.numel() for t in params),
        "init_hash": digest(params),
        "tokens_hash": digest([ids]),
        "train_hash": digest([ids[: args.steps]]),
        "validation_hash": digest([ids[args.steps :]]),
        "schedule": asdict(schedule) if schedule is not None else None,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "records": [],
    }
    if args.experts:
        metadata["square_weights"] = args.square_weights
        metadata["rotation_size"] = args.rotation_size
        metadata["experts"] = {
            "count": args.expert_count,
            "top_k": 4,
            "hidden": 128,
            "shared": args.expert_width,
        }
    print({k: v for k, v in metadata.items() if k != "records"}, flush=True)

    def forward(t):
        pred = model(t[:, :-1].contiguous()).float().flatten(0, 1)
        labels = t[:, 1:].reshape(-1)
        return torch.nn.functional.cross_entropy(pred, labels), (
            pred.argmax(1) == labels
        ).float().mean()

    train = torch.compile(
        forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )

    def step(tokens, mark=None):
        model.zero_grad(set_to_none=True)
        loss, _ = train(tokens)
        if mark is not None:
            mark("forward")
        loss.backward()
        if mark is not None:
            mark("backward")
        for p, master in zip(params, masters, strict=True):
            master.grad = p.grad.float()
        if mark is not None:
            mark("master_grads")
        norm = _clip_masters(masters, grad_clip)
        if mark is not None:
            mark("clip")
        opt.step()
        if mark is not None:
            mark("adamw")
        with torch.no_grad():
            torch._foreach_copy_(params, masters)
        if mark is not None:
            mark("weight_copy")
        return loss.detach(), norm

    return step, model, forward, metadata


def run(args, seed, ids):
    step, model, forward, metadata = make_training_step(args, seed, ids)

    @torch.no_grad()
    def evaluate(s, train_loss, norms=None, elapsed=None):
        model.eval()
        result = {"step": s, "train_loss": train_loss}
        if elapsed is not None:
            result["train_seconds"] = elapsed
            result["tokens_per_second"] = len(norms) * args.batch * args.seq / elapsed
        if norms is not None:
            result.update(
                grad_norm_mean=float(norms.mean()),
                grad_norm_max=float(norms.max()),
                clipped=int((norms > 1).sum()),
            )
        for key, mode in (("native", args.mode), ("common", "bf16")):
            for layer in model.layers:
                layer.mlp.mode = mode
            vals = torch.stack(
                [torch.stack(forward(t)) for t in ids[args.steps :]]
            ).mean(0)
            result[key] = {"loss": float(vals[0]), "accuracy": float(vals[1])}
        for layer in model.layers:
            layer.mlp.mode = args.mode
        model.train()
        metadata["records"].append(result)
        print(result, flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"{args.mode}-{seed}.json").write_text(
            json.dumps(metadata, allow_nan=False, indent=2) + "\n"
        )

    if args.mode == "delayed":
        # Prime each layer on the first training window, before graph tracing.
        with torch.no_grad():
            forward(ids[0])
    evaluate(0, None)
    losses, norms = [], []
    for i in range(args.steps):
        # Keep graph compilation, validation and logging out of steady throughput.
        if args.experts and i and i % 100 == 0:
            torch.cuda.synchronize()
            start = time.perf_counter()
        loss, norm = step(ids[i])
        norms.append(norm)
        losses.append(loss)
        if (i + 1) % 100 == 0 or i + 1 == args.steps:
            elapsed = None
            if args.experts and i >= 100:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
            evaluate(
                i + 1, float(torch.stack(losses).mean()), torch.stack(norms), elapsed
            )
            norms.clear()
            losses.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=("bf16", "mx", "fused_mx", "eden", "hidden", "delayed", *SWIGLU_MODES),
    )
    p.add_argument("output", type=Path)
    p.add_argument(
        "--plans",
        type=Path,
        help="Replay a shape/config JSON schedule for the eden arm",
    )
    p.add_argument(
        "--experts",
        action="store_true",
        help="Train with routed and shared SiTU experts",
    )
    p.add_argument("--expert-width", type=int, default=512)
    p.add_argument("--expert-count", type=int, default=16)
    p.add_argument(
        "--expert-plan", type=Path, help="SiTUExpertSchedule JSON for hidden routing"
    )
    p.add_argument("--square-weights", action="store_true")
    p.add_argument("--rotation-size", choices=(16, 32, 128), type=int, default=128)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=[711, 712, 713])
    p.add_argument(
        "--tokens", default="training_data/tinystories-train-00000.byte_tokens.npy"
    )
    args = p.parse_args()
    if (args.expert_width, args.expert_count) != (512, 16) and not args.experts:
        p.error("Expert dimensions require --experts")
    if args.experts and (
        args.expert_width <= 0
        or args.expert_width % 128
        or args.expert_count < 4
        or args.batch * args.seq * 4 % args.expert_count
    ):
        p.error(
            "Expected a 128-aligned width and enough experts for equal top-4 capacity"
        )
    if args.mode == "fused_mx" and args.expert_width > 1024:
        p.error("Fused MXFP8 backward requires width <= 1024")
    if (args.expert_plan or args.square_weights) and args.mode != "hidden":
        p.error("Expert schedule and square weights require hidden routing")
    if args.square_weights and args.rotation_size != 16:
        p.error("--square-weights requires --rotation-size 16")
    if args.rotation_size != 128 and args.mode != "hidden":
        p.error("Short rotations require hidden routed experts")
    if args.mode in ("hidden", "fused_mx") and not args.experts:
        p.error("hidden and fused_mx require --experts")
    if args.experts and (
        args.plans
        or args.mode not in ("mx", "fused_mx", "eden", "hidden", "bf16")
        or args.batch * args.seq % 128
    ):
        p.error(
            "--experts needs mx/fused_mx/eden/hidden/bf16, token count divisible by 128 and no dense plan"
        )
    if args.plans and args.mode != "eden":
        p.error("--plans requires eden")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    data = np.load(args.tokens, mmap_mode="r")
    length = args.batch * (args.seq + 1)
    if min(args.steps, args.batch, args.seq) < 1 or (args.steps + 16) * length > len(
        data
    ):
        raise ValueError("Need positive dimensions and disjoint evaluation windows")
    tokens = np.concatenate([data[: args.steps * length], data[-16 * length :]])
    ids = torch.as_tensor(tokens.astype(np.int64), device="cuda").view(
        -1, args.batch, args.seq + 1
    )
    for seed in args.seeds:
        run(args, seed, ids)


if __name__ == "__main__":
    main()
