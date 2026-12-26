"""Exercise E32 resident schedules on complete live-router TinyStories decoders."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from rtx.autotune.situ_binding import bind_situ_prepared
from rtx.experimental_mxfp8_glu import saved_situ

from . import bind_situ_prepared as binding
from . import compare_situ_published_model as job
from . import train_situ_holdout as corpus

layer = binding.layer
base = layer.base
tune = layer.tune
label = layer.label
ROOT = layer.ROOT / "decoder"
SEEDS = (731, 732, 733)
DEPTH = 6
STEPS = 1000


class Expert(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, weight, inv, bank):
        ctx.bank = bank
        args, index, inverse, _ = bank.work
        for dst, src in ((args[0], x), (index, ids), (args[3], weight), (inverse, inv)):
            assert dst.shape == src.shape and dst.dtype == src.dtype, (
                dst.shape,
                dst.dtype,
                src.shape,
                src.dtype,
            )
            dst.copy_(src)
        bank.arm.graphs[0].replay()
        return bank.arm.values[0].clone()

    @staticmethod
    def backward(ctx, grad):
        bank = ctx.bank
        bank.work[3].copy_(grad)
        bank.arm.graphs[1].replay()
        _, dx, _, _, dw = bank.arm.values[:5]
        return dx.clone(), None, dw.clone(), None, None


class Bank(job.SparseSiTU):
    def forward(self, x):
        if self.mode == "bf16":
            return super().forward(x)
        z = x.flatten(0, 1)
        route = self.router(z)
        y = Expert.apply(z, *route, self)
        shared = saved_situ(
            z, self.shared_gate_up, self.shared_down, gate_tile=self.shared_gate_tile
        )
        return (y + shared.float()).bfloat16().view_as(x)


@torch.no_grad()
def build(tokens, seed, arms):
    torch.manual_seed(seed)
    cfg = job.DecoderConfig(
        vocab_size=257,
        max_seq_len=512,
        num_layers=len(arms),
        hidden_size=512,
        intermediate_size=1280,
        num_attention_heads=8,
        mlp_activation="situ",
        post_sublayer_norm=False,
    )
    model = job.DecoderOnlyTransformer(cfg, device="cuda")

    def init(w, std):
        w.copy_(
            torch.nn.init.trunc_normal_(
                torch.empty_like(w, dtype=torch.float32), std=std, a=-2 * std, b=2 * std
            )
        )

    init(model.embed_tokens.weight, 0.02)
    for block, (work, arm) in zip(model.layers, arms, strict=True):
        block.mlp.residual_initializer_range = 0.02 / math.sqrt(2 * len(arms))
        b = Bank(
            block.mlp, "mx", count=32, hidden=128, shared=512, tokens=tokens, top_k=4
        )
        b.work = work
        b.arm = arm
        b.gate_up.requires_grad_(False)
        b.down.requires_grad_(False)
        arm.opt.restore((b.gate_up, b.down))
        block.mlp = b
        a = block.self_attn
        assert (
            a.qk_norm is not None
            and a.rope.cos.dtype == a.rope.sin.dtype == torch.float32
        )
        for name, factor in (
            ("qkv_proj", 1),
            ("out_proj", 1 / math.sqrt(2 * len(arms))),
        ):
            proj = getattr(a, name)
            init(proj.weight, 0.02 * factor)
            setattr(a, name, job.Projection(proj, "mx", True, tokens=tokens))
    return model


def prepare(idx, reverse, number, folder):
    tr = layer.writers.screen.trace.transfer
    shape = tr.CASES[idx]
    workload = tune.PreparedWorkload(shape[1] * 8, 512, 32, "adamw", 1)
    plans = workload.candidates()
    loaded = tune.tune_situ_prepared(
        workload, recipe=tune.stable_id(layer.sources(idx)), output_dir=folder
    )
    assert loaded.evaluated_trials == 0
    specs = tr.plans(idx)
    work = base.pub.inputs(shape)
    ref = base.pub.oracle(*work)
    arms = {}
    order = plans[number:] + plans[:number]
    for p in order[::-1] if reverse else order:
        torch.manual_seed(708)
        arms[p] = layer.build(p, specs, work, ref)
    mx = base.build("mx", specs, work, ref)
    base.verify(
        {"separate": arms[plans[0]], **{label(p): arms[p] for p in plans[1:]}},
        work,
        [label(p) for p in plans[1:]],
    )
    samples = {p: [] for p in plans}
    traffic = torch.zeros(64 * 1024**2, device="cuda")

    def reset():
        for arm in arms.values():
            arm.opt.restore(work[0][1:3])

    def measure():
        for i in range(-1, 4):
            block = {p: [] for p in plans}
            for p in layer.order(plans, i, reverse):
                torch.manual_seed(8751 + 100 * i + len(block[p]))
                block[p].append(base.pub.clock(arms[p], 6, traffic)[-1])
            for p in plans:
                base.valid(arms[p])
                base.equal(arms[plans[0]], arms[p])
                if i >= 0:
                    samples[p].append(block[p])
        return samples

    with torch.random.fork_rng(devices=[0]):
        winner, graph = bind_situ_prepared(
            workload, loaded.config, arms, measure=measure, reset=reset
        )
    print("resident", number, label(winner), flush=True)
    log = {
        "cached": label(loaded.config),
        "winner": label(winner),
        "samples": {label(p): samples[p] for p in plans},
    }
    return {
        k: (work, v)
        for k, v in (("selected", graph), ("reference", arms[plans[0]]), ("mx", mx))
    }, log


def data(seed, tokens, steps):
    arr = np.load(corpus.TOKENS, mmap_mode="r")
    batch = tokens // 512
    n = steps * batch
    size = batch * 16 * 513
    assert len(arr) > n * 513 + size
    perm = np.random.Generator(np.random.PCG64(seed)).permutation(n)
    train = arr[: n * 513].reshape(n, 513)[perm].reshape(steps, batch, 513)
    held = arr[-size:].reshape(16, batch, 513)
    return train, held


def smoke(args, idx, folder):
    job.settings()
    arms, _ = prepare(idx, args.reverse, 0, folder)
    tensors = [
        torch.as_tensor(x.astype("int64"), device="cuda")
        for x in data(731, args.tokens, 4)
    ]
    result = {k: train(args.tokens, 731, [a], *tensors, 4, k) for k, a in arms.items()}
    assert result["reference"] == result["selected"]


def sources(idx):
    return {
        "binding": binding.sources(idx),
        "experiment": {
            str(p): layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_bound.py"),
                ROOT / "protocol.md",
                Path("benchmarks/compare_situ_published_model.py"),
                Path("benchmarks/eden_sparse.py"),
                Path("benchmarks/train_eden_projection.py"),
                Path("benchmarks/train_situ_holdout.py"),
                Path("rtx/routing.py"),
                Path("rtx/models/decoder.py"),
                Path("rtx/experimental_mxfp8_glu.py"),
            )
        },
    }


def get_banks(model):
    return [block.mlp for block in model.layers]


def weights(opt):
    if isinstance(opt, base.Update):
        return [b.master for b in opt.banks]
    return opt.masters


@torch.no_grad()
def evaluate(model, held):
    rng = torch.cuda.get_rng_state()

    def score():
        return (
            torch.stack([torch.stack(job.evaluate(model, x)) for x in held])
            .mean(0)
            .tolist()
        )

    native = score()
    for block in model.layers:
        b = block.mlp
        gu, down = weights(b.arm.opt)
        b.gate_up.copy_(gu)
        b.down.copy_(down)
        b.mode = "bf16"
        block.self_attn.qkv_proj.mode = block.self_attn.out_proj.mode = "bf16"
    common = score()
    for block in model.layers:
        block.mlp.mode = "mx"
        block.self_attn.qkv_proj.mode = block.self_attn.out_proj.mode = "mx"
    assert torch.equal(rng, torch.cuda.get_rng_state())
    return {"native": native, "common": common}


def train(tokens, seed, arms, train_ids, held, end, key):
    model = build(tokens, seed, arms)
    init = job.digest(model.parameters())
    banks = get_banks(model)
    params = [p for p in model.parameters() if p.requires_grad]
    masters = [p.detach().float().clone().requires_grad_() for p in params]
    opt = torch.optim.AdamW(
        masters, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True
    )
    records = []
    history = []
    start = time.monotonic()
    last_routes = None
    for step, batch in enumerate(train_ids[:end], 1):
        model.zero_grad(set_to_none=True)
        loss, acc = job.evaluate(model, batch)
        loss.backward()
        with torch.no_grad():
            for p, m in zip(params, masters, strict=True):
                m.grad = p.grad.float()
            norm = torch.nn.utils.clip_grad_norm_(masters, 1.0)
            opt.step()
            torch._foreach_copy_(params, masters)
            for b in banks:
                b.arm.graphs[2].replay()
            history.append(
                torch.stack([loss.detach(), acc, norm, *(b.arm.norm for b in banks)])
            )
        if step % 100 and step != end:
            continue
        state = [*params, *masters]
        for m in masters:
            state.extend(opt.state[m].values())
        for b in banks:
            base.valid(b.arm)
            assert b.arm.opt.step.item() == step
            state.extend(b.arm.opt.state)
        assert all(
            torch.isfinite(t).all()
            for t in torch._foreach_norm([x for x in state if x.dtype == torch.float32])
        )
        routes = job.digest(b.work[1] for b in banks)
        assert last_routes != routes
        last_routes = routes
        rec = {
            "step": step,
            "state": job.digest(state),
            "routes": routes,
            "rng": job.digest([torch.cuda.get_rng_state()]),
            "grads": job.digest([t for b in banks for t in b.arm.values[1:5]]),
            **evaluate(model, held),
        }
        records.append(rec)
        print(
            key,
            seed,
            step,
            rec["native"],
            rec["common"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    hist = torch.stack(history)
    assert torch.isfinite(hist).all()
    return {
        "init": init,
        "records": records,
        "history": hist.tolist(),
        "parameters": model.num_parameters(),
    }


def run(args, idx, folder):
    args.out.mkdir(exist_ok=True, parents=True)
    out = args.out / str(args.tokens)
    out.mkdir(exist_ok=False)
    job.settings()
    setup = []
    groups = []
    for i in range(DEPTH):
        plans, log = prepare(idx, args.reverse, i, folder)
        setup.append(log)
        groups.append(plans)
    meta = {
        "sources": sources(idx),
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "setup": setup,
        "tokens": args.tokens,
    }
    corpus.control.write(out / "setup.json", meta)
    for n, seed in enumerate(SEEDS):
        train_data, held = data(seed, args.tokens, STEPS)
        tensors = [
            torch.as_tensor(t.astype("int64"), device="cuda")
            for t in (train_data, held)
        ]
        result = {
            "seed": seed,
            "hashes": [corpus.digest(t) for t in (train_data, held)],
        }
        keys = ["selected", "reference", "mx"]
        for key in keys[n:] + keys[:n]:
            result[key] = train(
                args.tokens, seed, [g[key] for g in groups], *tensors, STEPS, key
            )
            if "reference" in result and "selected" in result:
                assert result["reference"] == result["selected"], (
                    "NVFP4 trajectory mismatch"
                )
        assert result["selected"]["init"] == result["mx"]["init"]
        corpus.control.write(out / f"{seed}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    idx = 0 if a.tokens == 8192 else 5
    folder = a.cache / f"e32_{a.tokens}_{int(a.reverse)}"
    with torch.cuda.stream(torch.cuda.Stream()):
        (smoke if a.smoke else run)(a, idx, folder)
