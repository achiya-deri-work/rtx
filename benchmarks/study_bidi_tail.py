"""Fixed checkpoint forks, identical AdamW history and packed inputs across policies."""

import argparse
import copy
import hashlib
import itertools
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import rtx
from benchmarks import train_attention_convergence as large
from benchmarks.study_bidi_gradients import optimizer
from benchmarks.study_bidi_numerics import assign, policies, restore, score
from benchmarks.train_byte_attention import (
    ByteLM,
    capture,
    examples,
    split_windows,
    step_policy,
)
from benchmarks.train_decoder import _atomic_json, _atomic_torch_save, _sha256


class EncoderBlock(large.Block):
    """Keep the encoder's MXFP8 MLP even when switching attention to BF16."""

    policy = "panels"

    def forward(self, x, sin, cos, cu, arm):
        if self.policy == "panels":
            return super().forward(x, sin, cos, cu, arm)
        if self.policy not in ("bf16", "gain_k", "gain_qk") and not callable(self.policy):
            raise ValueError(self.policy)
        a = self.attn
        z = self.pre(x).bfloat16()
        q, k, v = (
            F.linear(z, m.weight.bfloat16()).view(-1, 8, large.HEAD_DIM)
            for m in (a.q_proj, a.k_proj, a.v_proj)
        )
        if self.policy in ("gain_k", "gain_qk"):
            from rtx._mxfp8_gain import prologue_gain_attention

            y = prologue_gain_attention(
                q,
                k,
                v,
                a.qk_weight,
                a.log_gain,
                sin,
                cos,
                a.eps,
                cu,
                large.BOUND,
                both=self.policy == "gain_qk",
            )
        else:
            q, k = rtx.qknorm_rope_scale(q, k, a.qk_weight, a.log_gain, sin, cos, a.eps, tuning_policy=False)
            if callable(self.policy):
                y = self.policy(q, k, v, cu, large.BOUND)
            else:
                y = rtx.flash_attention(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu,
                    cu_seqlens_k=cu,
                    max_seqlen_q=large.BOUND,
                    max_seqlen_k=large.BOUND,
                )
        x = x + F.linear(y.flatten(1), a.out_proj.weight.bfloat16())
        return x + rtx.mxfp8_mlp(
            self.mid(x).bfloat16(),
            self.up.weight.bfloat16(),
            self.down.weight.bfloat16(),
            activation="gelu",
            config=large.MLP,
        )


def restore_encoder(path, corpus, windows):
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["config"]
    if meta["corpus_sha256"] != _sha256(corpus) or meta["arm"] not in ("both", "reference"):
        raise ValueError("expected the matched 151M encoder pair")
    model = large.Encoder(meta["arm"])
    model.load_state_dict(state.pop("model"))
    for block in model.blocks:
        block.__class__ = EncoderBlock
    data = np.load(corpus, mmap_mode="r")
    _, offsets = split_windows(data, large.TOKENS, meta["steps"], large.HOLDOUT + large.VAL + 2, meta["seed"])
    if offsets.start != meta["holdout_start"]:
        raise ValueError("holdout moved")
    return model.cuda(), state, list(large.batches(data, offsets[:windows], 94627))


def train(args, model, state, report, batches):
    meta = state["meta"]
    start = state["step"]
    if start != meta["steps"]:
        raise ValueError("expected final optimizer checkpoint")
    if args.retrain:
        torch.manual_seed(meta["seed"])
        initial = ByteLM("bidi", False, meta["depth"], meta["bound"], meta["dim"])
        digest = hashlib.sha256()
        large.digest_batch(digest, (p.detach() for p in initial.parameters()))
        if digest.hexdigest() != meta["initial"]:
            raise ValueError("initial parameter digest mismatch")
        model.load_state_dict(initial.state_dict())
        start = 0
        args.steps = meta["steps"]
    data = np.load(args.corpus, mmap_mode="r")
    offsets, _ = split_windows(data, meta["tokens"], start + args.steps, 160, meta["seed"])

    def batch(step):
        offset = offsets[step - 1]
        return examples(
            data[offset : offset + meta["tokens"]],
            meta["bound"],
            mlm=True,
            seed=meta["seed"] + step,
            rate=step_policy(step, args.steps, meta["lr"])[1] if args.retrain else 0.15,
        )

    choices = policies(len(model.blocks))
    choices.update(gain_k="gain_k", gain_qk="gain_qk")
    arms = {}
    buffers = [v.cuda() for v in batch(start + 1)]
    for name in args.arms:
        m = copy.deepcopy(model)
        assign(m, choices[name])
        if args.retrain:
            groups = [
                {
                    "params": [p for p in m.parameters() if (p.ndim == 2) == decay],
                    "weight_decay": 0.1 if decay else 0.0,
                }
                for decay in (True, False)
            ]
            opt = torch.optim.AdamW(groups, lr=meta["lr"], betas=(0.9, 0.95), fused=True)
        else:
            opt = optimizer(m, state["optimizer"])
        if any(int(v["step"]) != start for v in opt.state.values()):
            raise RuntimeError("optimizer step mismatch")
        graph, loss = capture(m, buffers)
        arms[name] = m, opt, graph, loss
    rates = {g["lr"] for _, opt, _, _ in arms.values() for g in opt.param_groups}
    if len(rates) != 1 or not math.isclose(next(iter(rates)), meta["lr"] * (1 if args.retrain else 0.1)):
        raise RuntimeError("unexpected terminal LR")
    report.update(
        lr=rates.pop(),
        steps=args.steps,
        mask_rate="scheduled" if args.retrain else 0.15,
        retrain=args.retrain,
        history={k: [] for k in arms},
    )
    # Every policy sees each pack exactly once. Rotate order to balance clocks.
    orders = list(itertools.permutations(arms))
    digest = hashlib.sha256()
    targets = 0
    for i in range(args.steps):
        incoming = batch(start + i + 1)
        large.digest_batch(digest, incoming)
        targets += int((incoming[1] != -100).sum())
        for dst, src in zip(buffers, incoming, strict=True):
            dst.copy_(src, non_blocking=True)
        for name in orders[i % len(orders)]:
            m, opt, graph, loss = arms[name]
            if args.retrain:
                for group in opt.param_groups:
                    group["lr"] = step_policy(i + 1, args.steps, meta["lr"])[0]
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, foreach=True)
            opt.step()
            b.record()
            bits, grad = torch.stack((loss / math.log(2), norm)).tolist()
            if not math.isfinite(bits + grad):
                raise ArithmeticError((name, i))
            report["history"][name].append([bits, grad, a.elapsed_time(b)])
        if (i + 1) % (512 if args.retrain else 128) == 0 or i + 1 in (1, args.steps):
            print(i + 1, {k: r[-1][:2] for k, r in report["history"].items()}, flush=True)
            report.update(stream=digest.hexdigest(), targets=targets)
            _atomic_json(args.output, report)
    if args.retrain and report["stream"] != state["stream"]:
        raise RuntimeError("training packs or masks changed")
    for name, (m, opt, graph, loss) in arms.items():
        params = list(m.parameters())
        if not all(int(v["step"]) == start + args.steps for v in opt.state.values()):
            raise ArithmeticError("incorrect optimizer step count")
        tensors = params + [v[k] for v in opt.state.values() for k in ("exp_avg", "exp_avg_sq")]
        if not torch.stack([t.isfinite().all() for t in tensors]).all().item():
            raise ArithmeticError("nonfinite parameter or moment")
        if args.retrain:
            _atomic_torch_save(
                args.output.with_suffix(f".{name}.pt"),
                {
                    "meta": meta,
                    "model": m.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": args.steps,
                    "stream": report["stream"],
                    "arm": name,
                },
            )
        for policy in (name, "bf16"):
            assign(m, choices[policy])
            key = f"{name}/{policy}"
            report["scores"][key] = score(m, batches)
            print(key, report["scores"][key]["bits"], flush=True)
            _atomic_json(args.output, report)
            if name == "bf16":
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--windows", type=int, default=128)
    parser.add_argument("--arms", nargs="+", default=["bf16", "panels", "tail_3"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--encoder", action="store_true", help="score 151M checkpoint with fixed MLP")
    mode.add_argument(
        "--retrain", action="store_true", help="repeat full original byte training from initialization"
    )
    args = parser.parse_args()
    if not 1 <= args.windows <= (large.HOLDOUT if args.encoder else 128):
        parser.error("invalid scoring window count")
    if (
        set(args.arms)
        - {"bf16", "panels", "gain_k", "gain_qk", "tail_1", "tail_2", "tail_3", "tail_4", "tail_6"}
        or not 1 <= len(args.arms) <= 4
        or len(set(args.arms)) != len(args.arms)
    ):
        parser.error("choose up to four attention policies")
    with torch.cuda.stream(torch.cuda.Stream()):
        report = {
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(),
            "checkpoint": _sha256(args.checkpoint),
            "scores": {},
            "windows": args.windows,
        }
        if args.encoder:
            model, state, batches = restore_encoder(args.checkpoint, args.corpus, args.windows)
            report["meta"] = state["config"]
            choices = policies(len(model.blocks))
            choices.update(gain_k="gain_k", gain_qk="gain_qk")
            for name in args.arms:
                assign(model, choices[name])
                report["scores"][name] = score(model, batches)
                print(name, report["scores"][name]["bits"], flush=True)
                _atomic_json(args.output, report)
        else:
            model, state, batches = restore(args.checkpoint, args.corpus)
            report.update(meta=state["meta"], parent=state["arm"])
            train(args, model, state, report, batches[: args.windows])


if __name__ == "__main__":
    main()
