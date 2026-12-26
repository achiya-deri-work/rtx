"""Matched dense bidirectional SiTU training with frozen per-width schedules."""

import argparse
import gc
import json
import math
import time
from hashlib import sha256
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from torch import nn

from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_mxfp8_glu import saved_situ
from rtx.experimental_situ_eden import SiTUSchedule, situ_eden

from . import compare_situ_published_model as job
from . import masked_embedding, situ_h128_front
from .compare_situ_e32_decoder import DecoderArm
from .e32_masked import batches, common_readout
from .report_e32_masked import OPTS, SEEDS
from .tail_thorough import mx_linear
from .tune_masked_dense import SHAPES, TOKENS

DATA = Path("training_data/tinystories-train-00000.byte_tokens.npy")


class Direct(nn.Module):
    def __init__(self, layer, plan):
        super().__init__()
        self.weight = layer.weight
        self.plan = plan

    def forward(self, x):
        return direct_projection(x.contiguous(), self.weight, **self.plan)


class Dense(nn.Module):
    dense_only = True

    def __init__(self, layer, mx, plan):
        super().__init__()
        self.gate_up_proj, self.down_proj = layer.gate_up_proj, layer.down_proj
        self.mx = mx
        self.plan = plan["mx"] if mx else SiTUSchedule(**plan["nv"])

    def forward(self, x):
        g, w = self.gate_up_proj.weight, self.down_proj.weight
        if self.mx:
            return saved_situ(x.flatten(0, 1), g, w, **self.plan).view_as(x)
        return situ_eden(x, g, w, schedule=self.plan, rotation_size=16)


@torch.no_grad()
def build(a, key):
    assert key in ("mx", "publish")
    mx = key == "mx"
    torch.manual_seed(a.seed)
    d = a.plans["width"]
    h, depth = SHAPES[d]
    cfg = job.DecoderConfig(
        vocab_size=258,
        max_seq_len=512,
        num_layers=depth,
        hidden_size=d,
        intermediate_size=h,
        num_attention_heads=d // 64,
        mlp_activation="situ",
        post_sublayer_norm=False,
        qk_norm=True,
    )
    model = job.DecoderOnlyTransformer(cfg, device="cuda")

    def init(weight, std):
        tmp = torch.empty_like(weight, dtype=torch.float32)
        weight.copy_(nn.init.trunc_normal_(tmp, std=std, a=-2 * std, b=2 * std))

    init(model.embed_tokens.weight, 0.02)
    down = 0.02 / math.sqrt(2 * depth)
    for layer in model.layers:
        att = layer.self_attn
        att.causal = False
        assert (
            att.qk_norm.eps == 1e-6
            and att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        )
        init(layer.mlp.gate_up_proj.weight, 0.02)
        init(layer.mlp.down_proj.weight, down)
        layer.mlp = Dense(layer.mlp, mx, a.plans["situ"])
        for role, std in (("qkv", 0.02), ("out", down)):
            name = role + "_proj"
            proj = getattr(att, name)
            init(proj.weight, std)
            if mx:
                linear = job.Projection(proj, "mx", True, tokens=TOKENS)
                linear.f, linear.b = mx_linear(
                    a.plans[role]["mx"], TOKENS, *linear.weight.shape
                )
            else:
                linear = Direct(proj, a.plans[role]["nv"])
            setattr(att, name, linear)
    situ_h128_front.install(model, "paired")
    masked_embedding.install(model)
    return model


def verify(arm, opt):
    assert not arm.opt.banks and arm.opt.step.item() == arm.cursor == arm.replay.count
    assert len(arm.opt.embedded) == (4 * len(arm.model.layers) if opt == "muon" else 0)
    if opt == "muon":
        parts = {id(p): rows for p, _, _, rows in arm.opt.embedded}
        for block in arm.model.layers:
            assert parts[id(block.self_attn.qkv_proj.weight)] == 64
            assert (
                parts[id(block.mlp.gate_up_proj.weight)]
                == arm.model.config.intermediate_size
            )
    assert arm.model.lm_head.weight is arm.model.embed_tokens.weight
    assert all(
        not layer.self_attn.causal
        and layer.self_attn.forward.__func__ is situ_h128_front._attention
        for layer in arm.model.layers
    )


def run(opt, seed, screen, repeats, snapshot, *, group_dense_muon=False):
    if group_dense_muon and opt != "muon":
        raise ValueError("Dense Muon batching requires the Muon optimizer")
    raw = screen.read_bytes()
    plans = json.loads(raw)
    assert plans["tokens"] == TOKENS and plans["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=TOKENS // 512,
        seq=512,
        steps=12 + 16 * repeats,
        masked_bytes=True,
        inline_phases=True,
        plans=plans,
        group_dense_muon=group_dense_muon,
    )
    ids, task = batches(DATA, a)
    held = ids[a.steps :]
    reverse = (seed + OPTS.index(opt)) % 2
    orders = [
        s.translate(str.maketrans("AB", "BA")) if reverse else s for s in job.ORDERS
    ]
    arms, setup, rows = {}, {}, []
    for k in "BA" if reverse else "AB":
        start = time.monotonic()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        arm = DecoderArm(a, "mx" if k == "A" else "publish", ids, model_factory=build)
        assert (arm.opt.dense_plan is not None) == group_dense_muon
        arms[k] = arm
        setup[k] = {
            "seconds": time.monotonic() - start,
            "resident": torch.cuda.memory_allocated() - before,
            "peak_extra": torch.cuda.max_memory_allocated() - before,
        }
        verify(arm, opt)
    mx, nv = arms["A"], arms["B"]
    assert mx.init == nv.init
    start_scores = {k: r.check(held) for k, r in arms.items()}
    for i, order in enumerate(orders):
        if i:
            time.sleep(4)
        for k in order:
            arm = arms[k]
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            gpu = arm.advance(repeats)
            wall = (time.perf_counter() - start) * 1000 / repeats
            peak = torch.cuda.max_memory_allocated() - before
            native = arm.check(held)
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            rows.append(
                {
                    "group": i,
                    "arm": k,
                    "step": arm.cursor,
                    "gpu_ms": gpu,
                    "wall_ms": wall,
                    "peak_extra": peak,
                    "phase_ms": arm.phase_times[-1],
                    "native": native,
                }
            )
        assert mx.cursor == nv.cursor
        scores = {k: next(r for r in reversed(rows) if r["arm"] == k) for k in arms}
        scores["B"]["common"] = common_readout(
            mx, nv, held, {"mx": scores["A"]["native"]}
        )["publish"]
        assert nv.check(held) == scores["B"]["native"]
        print(
            "checked",
            opt,
            seed,
            mx.cursor,
            scores["A"]["native"],
            scores["B"]["native"],
            scores["B"]["common"],
            flush=True,
        )
    for arm in arms.values():
        verify(arm, opt)
        assert arm.cursor == a.steps
        assert all(torch.isfinite(t).all() for t in arm.opt.state())
        assert torch.isfinite(torch.tensor(arm.history)).all()
    ratios = {
        clock: [
            median(r[clock] for r in rows if r["group"] == g and r["arm"] == "A")
            / median(r[clock] for r in rows if r["group"] == g and r["arm"] == "B")
            for g in range(4)
        ]
        for clock in ("gpu_ms", "wall_ms")
    }
    print("speedups", ratios, flush=True)
    if snapshot:
        with snapshot.open("xb") as f:
            torch.save(nv.model.state_dict(), f)
    return {
        "opt": opt,
        "group_dense_muon": group_dense_muon,
        "seed": seed,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "orders": orders,
        "setup": setup,
        "rows": rows,
        "ratios": ratios,
        "init": mx.init,
        "params": sum(p.numel() for p in mx.model.parameters()),
        "data": job.digest(ids[: a.steps].split(64)),
        "validation": job.digest([held]),
        "task": task,
        "steps": a.steps,
        "repeats": repeats,
        "start_scores": start_scores,
        "history": {k: r.history for k, r in arms.items()},
        "screen": sha256(raw).hexdigest(),
        "recipe": {
            "qk_norm": "rms",
            "attention": "bidirectional_bf16",
            "A": "mxfp8",
            "B": "nvfp4",
            "width": plans["width"],
            "depth": mx.model.config.num_layers,
            "hidden": mx.model.config.intermediate_size,
            "head_dim": 64,
            "tokens": TOKENS,
        },
        "sources": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    "benchmarks/train_masked_dense.py",
                    "benchmarks/e32_masked.py",
                    "benchmarks/compare_situ_published_model.py",
                    "benchmarks/situ_h128_front.py",
                    "benchmarks/situ_dense_muon.py",
                    "benchmarks/masked_embedding.py",
                    "rtx/experimental_situ_eden.py",
                    "rtx/experimental_mxfp8_glu.py",
                    "rtx/experimental_direct_projection.py",
                    "rtx/models/decoder.py",
                ),
            )
        },
    }


if __name__ == "__main__":
    from torch.utils.cpp_extension import load

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=OPTS)
    p.add_argument("screen", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--group-dense-muon", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--repeats", type=int, choices=(2, 93), default=93)
    p.add_argument(
        "--snapshot", type=Path, help="Save seed 741 NVFP4-trained BF16 weights locally"
    )
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    job.settings()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(
                args.opt,
                seed,
                args.screen,
                args.repeats,
                args.snapshot if seed == 741 else None,
                group_dense_muon=args.group_dense_muon,
            )
            path.write_text(json.dumps(result, allow_nan=False) + "\n")
            print("saved", path, flush=True)
            gc.collect()
