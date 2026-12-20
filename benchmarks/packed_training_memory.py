"""Fixed-budget training measurements for packed image encoders and byte decoders."""

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import rtx
from benchmarks.square_mlp import square_ste
from benchmarks.train_packed_imagenette import SHAPES, optimizer
from benchmarks.train_packed_stack import Geometry, Model, sha

GIB = 1 << 30
CONFIG = rtx.MXFP8AttentionConfig(qkv_projection="combined")
# Emulation is only useful for numerical training comparisons. Keep these
# modes out of the throughput and memory-budget benchmark choices.
NUMERIC_PROBES = ("square_probe", "row_probe")
OPTIONS = {
    "bf16": None,
    "saved": (False, False, "mxfp8"),
    "recompute": (False, False, "recompute"),
    "norm": (False, True, "recompute"),
    "packed": (True, False, "recompute"),
    "packed_saved": (True, False, "mxfp8"),
    "reuse": (False, "selective", "recompute"),
    "reuse_o": (True, "selective", "recompute"),
    "selective": (False, "selective", "recompute"),
    "selective_o": (True, "selective", "recompute"),
    "selective_saved": (True, "selective", "mxfp8"),
    "rms_standard": (False, False, "recompute"),
    "rms_dual": (False, False, "recompute"),
    "rms_checkpointed": (False, False, "recompute"),
}


def geometry(task, tokens):
    if task == "vit":
        return Geometry(24, 24, 64, 13, tokens, 4096, False)
    return Geometry(12, 3, 128, 16, tokens, 2048, True)


def block_step(block, x, cu, s, c, mode, return_mid=False):
    if mode == "bf16":
        return block(x, cu, s, c, False)
    packed, norm, state = OPTIONS["recompute" if mode in NUMERIC_PROBES else mode]
    a = block.a
    cfg = rtx.MXFP8AttentionConfig(qkv_projection="combined", output_storage="mxfp8") if packed else CONFIG

    def attention(inp):
        z = block.pre(inp.float()).bfloat16()
        weights = tuple(m.weight.bfloat16() for m in (a.q_proj, a.k_proj, a.v_proj, a.out_proj))
        return rtx.mxfp8_attention(
            z,
            *weights,
            head_dim=block.geometry.dim,
            cu_seqlens=cu,
            max_seqlen=block.geometry.bound,
            qk_weight=a.qk_weight,
            log_gain=a.log_gain,
            sin=s,
            cos=c,
            config=cfg,
            causal=block.geometry.causal,
            eps=a.eps,
        )

    def mlp(inp):
        if mode.startswith("rms_"):
            return rtx.mxfp8_mlp(
                inp,
                block.up.weight.bfloat16(),
                block.down.weight.bfloat16(),
                norm_weight=block.mid.weight,
                norm_eps=block.mid.eps,
                norm_policy=mode[4:],
            )
        z = block.mid(inp.float()).bfloat16()
        if mode in NUMERIC_PROBES:
            z = square_ste(z, "square" if mode == "square_probe" else "row")
        return rtx.mxfp8_mlp(
            z,
            block.up.weight.bfloat16(),
            block.down.weight.bfloat16(),
            backward_state=state,
            config=block.scratch if mode in ("reuse", "reuse_o") else None,
        )

    def run(fn, inp):
        if norm == "selective":
            return checkpoint(
                fn,
                inp,
                use_reentrant=False,
                preserve_rng_state=False,
                context_fn=rtx.mxfp8_checkpoint_contexts,
            )
        if norm:
            return checkpoint(fn, inp, use_reentrant=False, preserve_rng_state=False)
        return fn(inp)

    x = x + run(attention, x)
    y = x + run(mlp, x)
    return (y, x) if return_mid else y


class Stack(Model):
    def __init__(self, geom, mode=None):
        super().__init__(geom)
        if mode in ("reuse", "reuse_o"):
            from rtx.training_memory import shared_mlp_config

            width = geom.heads * geom.dim
            cfg = shared_mlp_config(geom.tokens, width, 2 * width, width)
            for block in self.blocks:
                block.scratch = cfg
        self.call = torch.compile(
            block_step, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

    def forward(self, batch, mode):
        src, cu, s, c, pool, labels = batch
        x = self.entry(src).bfloat16() if self.lm else F.linear(src, self.entry.weight.bfloat16())
        for block in self.blocks:
            x = self.call(block, x, cu, s, c, mode)
        if self.lm:
            logits = F.linear(self.norm(x.float()).bfloat16(), self.entry.weight.bfloat16()).float()
        else:
            logits = self.head(self.norm(pool @ x.float()))
        return F.cross_entropy(logits, labels, label_smoothing=0.0 if self.lm else 0.1), logits.detach()


def synthetic(geom, variant=0):
    n = geom.tokens
    if geom.causal:
        lengths = [2048] * (n // 2048)
        src = torch.randint(256, (n,), device="cuda")
        labels = src.roll(-1)
        labels[2047::2048] = -100
        pool = None
        phase = torch.outer(torch.arange(n).remainder(2048).float(), 160000.0 ** (-torch.arange(64) / 64))
    else:
        # For partial packs maintain the same token count per image on average.
        base = SHAPES[("mixed", "tails", "outlier", "compact")[variant % 4]]
        batch = n // 1024
        shapes = base * (batch // 16) + SHAPES["compact"][: batch % 16]
        lengths = [h * w for h, w in shapes]
        src = torch.randn(n, 192, device="cuda", dtype=torch.bfloat16)
        labels = torch.randint(10, (batch,), device="cuda")
        owner = torch.arange(batch).repeat_interleave(torch.tensor(lengths))
        pool = (F.one_hot(owner, batch).T.float() / torch.tensor(lengths)[:, None]).cuda()
        coords = torch.cat([torch.cartesian_prod(torch.arange(h), torch.arange(w)) for h, w in shapes])
        phase = (coords[:, :, None] * (10000.0 ** (-torch.arange(16) / 16))).flatten(1)
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32).cuda()
    return src, cu, phase.sin().cuda(), phase.cos().cuda(), pool, labels


def observe():
    import os

    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            device,
            "--query-gpu=uuid,clocks.sm,power.draw,memory.used,temperature.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def measure(args):
    torch.manual_seed(args.seed)
    if args.budget_gib:
        # Limit the allocator before even moving the model to CUDA. Leave
        # one GiB outside it for the runtime and libraries on a clean GPU.
        _, total = torch.cuda.mem_get_info()
        cap = (args.budget_gib - 1) * GIB
        torch.cuda.set_per_process_memory_fraction(min(cap / total, 1.0))
    geom = geometry(args.task, args.tokens)
    model = Stack(geom, args.mode)
    info = {
        "command": sys.argv,
        "model": geom._asdict(),
        "torch": str(torch.__version__),
        "before": observe(),
        "parameters": sum(x.numel() for x in model.parameters()),
        "init": sha(model.parameters()),
        "mode": args.mode,
        "budget_gib": args.budget_gib,
    }
    model.cuda()
    params = list(model.parameters())
    lr = torch.zeros((), device="cuda")
    opt = optimizer(model, lr)
    batch = synthetic(geom)
    info["lengths"] = batch[1].diff().tolist()
    info["batch"] = sha(x.float() for x in batch if x is not None)

    def step():
        loss, _ = model(batch, args.mode)
        live = torch.cuda.memory_allocated()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach(), norm, live

    print("warming", args.task, args.mode, args.tokens, info["parameters"])
    start = time.monotonic()
    for _ in range(3):
        loss, norm, _ = step()
    torch.cuda.synchronize()
    info["warm_s"] = time.monotonic() - start
    info["baseline"] = torch.cuda.memory_allocated()
    info["warm_reserved"] = torch.cuda.max_memory_reserved()
    retries = torch.cuda.memory_stats()["num_alloc_retries"]
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    info["external"] = total - free - torch.cuda.memory_reserved()
    info["times"] = []
    tick, tock = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(args.steps):
        tick.record()
        loss, norm, live = step()
        tock.record()
        tock.synchronize()
        info["times"].append(tick.elapsed_time(tock))
        if not math.isfinite(loss.item() + norm.item()):
            raise ArithmeticError("nonfinite training step")
    free, total = torch.cuda.mem_get_info()
    info["external"] = max(info["external"], total - free - torch.cuda.memory_reserved())
    info.update(
        live=live,
        loss=loss.item(),
        grad=norm.item(),
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        after=observe(),
        graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"],
        retries=torch.cuda.memory_stats()["num_alloc_retries"] - retries,
    )
    if info["graphs"] != graphs:
        raise RuntimeError("compiled graph changed during timing")
    if (
        args.budget_gib
        and max(info["warm_reserved"], info["reserved"]) + info["external"] > args.budget_gib * GIB
    ):
        raise RuntimeError("CUDA footprint exceeds requested budget")
    print(
        "done",
        args.mode,
        round(statistics.median(info["times"]), 3),
        *[round(info[k] / GIB, 3) for k in ("baseline", "live", "peak", "reserved", "external")],
        info["loss"],
        info["grad"],
    )
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("vit", "lm"))
    p.add_argument("mode", choices=OPTIONS)
    p.add_argument("tokens", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--seed", type=int, default=923)
    p.add_argument("--budget-gib", type=int, help="Total device budget, including 1 GiB outside PyTorch")
    args = p.parse_args()
    if args.budget_gib is not None and args.budget_gib <= 1:
        p.error("budget must exceed one GiB")
    limit = 65536 if args.task == "vit" else 131072
    if args.tokens % 2048 or not 2048 <= args.tokens <= limit or args.steps < 1:
        p.error(f"expected 2048-aligned token count in [2048,{limit}] and positive steps")
    result = measure(args)
    args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
