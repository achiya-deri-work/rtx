"""Matched TinyStories byte LM training with only the SiTU path varied."""

import argparse
import json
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


class Dense(nn.Module):
    def __init__(self, source, mode, schedule=None):
        super().__init__()
        self.source = source
        self.mode = mode
        self.schedule = schedule
        self.cfg = forward_config(source.down_proj.weight.shape[-1], four_over_six=True)

    def forward(self, x):
        if self.mode == "bf16":
            return self.source(x)
        gu, w = self.source.gate_up_proj.weight, self.source.down_proj.weight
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
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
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


def run(args, seed, ids):
    torch.manual_seed(seed)
    cfg = DecoderConfig(
        vocab_size=257,
        max_seq_len=args.seq,
        num_layers=6,
        hidden_size=512,
        intermediate_size=1280,
        num_attention_heads=8,
        mlp_activation="situ",
    )
    schedule = None
    if args.plans:
        schedule = load_schedule(
            args.plans, (args.batch * args.seq, cfg.hidden_size, cfg.intermediate_size)
        )
    model = DecoderOnlyTransformer(cfg, device="cuda")
    for layer in model.layers:
        layer.mlp = Dense(layer.mlp, args.mode, schedule)
    params = list(model.parameters())
    masters = [t.detach().float().clone().requires_grad_() for t in params]
    opt = torch.optim.AdamW(
        masters, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=True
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

    @torch.no_grad()
    def evaluate(s, train_loss, norms=None):
        model.eval()
        result = {"step": s, "train_loss": train_loss}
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
        model.zero_grad(set_to_none=True)
        loss, _ = train(ids[i])
        loss.backward()
        for p, master in zip(params, masters, strict=True):
            master.grad = p.grad.float()
        norms.append(torch.nn.utils.clip_grad_norm_(masters, 1.0, foreach=True))
        opt.step()
        with torch.no_grad():
            torch._foreach_copy_(params, masters)
        losses.append(loss.detach())
        if (i + 1) % 100 == 0 or i + 1 == args.steps:
            evaluate(i + 1, float(torch.stack(losses).mean()), torch.stack(norms))
            norms.clear()
            losses.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("bf16", "mx", "eden", "delayed"))
    p.add_argument("output", type=Path)
    p.add_argument(
        "--plans",
        type=Path,
        help="Replay a shape/config JSON schedule for the eden arm",
    )
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=[711, 712, 713])
    p.add_argument(
        "--tokens", default="training_data/tinystories-train-00000.byte_tokens.npy"
    )
    args = p.parse_args()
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
