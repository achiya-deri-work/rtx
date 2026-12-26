"""Check the two dense SiTU prenorms in isolation and in the fullgraph decoder."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch._inductor import config

from . import profile_tail_fullgraph as full
from . import profile_tail_prenorm_model as qkv
from . import tail_situ_norm as situ
from .compare_fused_situ_eden import capture, measure

perf = full.perf


def source():
    return sha256(
        b"".join(Path(m.__file__).read_bytes() for m in (situ, qkv.pre, qkv.dw, full))
        + Path(__file__).read_bytes()
    ).hexdigest()


def selected(record, mode):
    p = record["models"][mode]["plans"]["situ"]
    if mode == "mx":
        return p["specs"][p["index"]]
    return situ.nv._DenseRotationPlan(**p["plan"])


def stage(record, mode):
    plan = selected(record, mode)
    layout = perf.layers.Layout(**record["setup"]["layout"])
    k, h = layout.width, layout.hidden
    m = record["setup"]["batch"] * 512

    def inputs(seed):
        torch.manual_seed(seed)
        return [
            (torch.randn(*s, device="cuda") * scale + offset).bfloat16()
            for s, scale, offset in (
                ((m, k), 0.4, 0),
                ((k,), 0.1, 1),
                ((2 * h, k), 0.02, 0),
                ((k, h), 0.005, 0),
                ((m, k), 0.01, 0),
            )
        ]

    *args, dy = inputs(1714)
    for t in args:
        t.requires_grad_()

    def baseline(z, gu, down):
        if mode == "mx":
            return situ.mx.saved_situ(z, gu, down, gate_tile=plan)
        return situ.nv.situ_eden(z, gu, down, schedule=plan, rotation_size=16)

    def original(x, g, gu, down):
        return baseline(perf.layers.normalized(x, g, 1e-6), gu, down)

    def separate(x, g, gu, down):
        z = qkv.pre._Norm.apply(x, g, gu[: 3 * k].detach(), "base")[0]
        return baseline(z, gu, down)

    def fused(x, g, gu, down):
        return situ.project(x, g, gu, down, plan)

    saved = {}

    def record_graph(key, fn):
        inputs = {t.data_ptr() for t in args}

        def observe(t):
            if torch.cuda.is_current_stream_capturing():
                saved.setdefault(key, []).append(
                    (list(t.shape), str(t.dtype), t.data_ptr() in inputs)
                )
            return t

        with torch.autograd.graph.saved_tensors_hooks(observe, lambda t: t):
            return capture(fn, args, dy)

    hint = full.BackwardDraws(layout, m)
    hint.expected = hint.expected[:1]
    with config.patch(
        fallback_random=True, emulate_precision_casts=True, joint_custom_pre_pass=hint
    ):
        arms = {
            name: record_graph(name, fn)
            for name, fn in (
                ("original", original),
                ("separate", separate),
                ("fused", fused),
            )
        }
    print("SAVED", mode, saved, flush=True)
    if any(
        s == [m, k] and not alias and t == "torch.bfloat16"
        for s, t, alias in saved["fused"]
    ):
        raise ValueError("Unexpected BF16 copy")
    checks = []
    for seed in (1715, 1716):
        with torch.no_grad():
            for a, b in zip([*args, dy], inputs(seed), strict=True):
                a.copy_(b)
        out = {}
        for label, (f, b, y, g) in arms.items():
            torch.cuda.manual_seed(seed)
            f.replay()
            b.replay()
            out[label] = (y.detach(), *g, torch.cuda.get_rng_state())
        rel = {}
        for label, a, b, c in zip(
            ("y", "x", "gain", "gu", "down", "rng"),
            out["original"],
            out["separate"],
            out["fused"],
            strict=True,
        ):
            if not torch.equal(b, c) or not torch.isfinite(c).all():
                raise ValueError((label, mode, torch.count_nonzero(b != c).item()))
            if label == "rng":
                if not torch.equal(a, c):
                    raise ValueError("Changed RNG")
            else:
                rel[label] = float((c.float() - a.float()).norm() / a.float().norm())
        checks.append(rel)
    print("CHECKED", mode, checks, flush=True)
    return {
        "saved": saved,
        "exact_separate": True,
        "rel_l2": checks,
        "timing": measure(arms, ("original", "fused"), replays=16),
    }


class Block(qkv.Block):
    def __init__(self, block, norm, core):
        super().__init__(block, norm, core)
        mlp = block.mlp
        self.plan = (
            mlp.spec
            if mlp.mode == "mx"
            else situ.nv._DenseRotationPlan(
                **{name: getattr(mlp.schedule, name) for name in situ.nv._DENSE_FIELDS}
            )
        )
        if (
            block.pre_feedforward_layernorm.eps != 1e-6
            or block.input_layernorm.eps != 1e-6
        ):
            raise ValueError("Unexpected RMSNorm epsilon")

    def forward(self, x):
        block = self.block
        attn = block.self_attn
        qkv = attn.qkv_proj
        projected = qkv_module.project(
            x, block.input_layernorm.weight, qkv.weight, qkv.spec
        )
        c, s = attn.rope.values(projected.shape[1])
        qk = attn.qk_norm
        y = self.core(projected, qk.q_weight, qk.k_weight, c, s, qk.eps)
        x = x + block.post_attention_layernorm(attn.out_proj(y))
        mlp = block.mlp.source
        z = situ.project(
            x,
            block.pre_feedforward_layernorm.weight,
            mlp.gate_up_proj.weight,
            mlp.down_proj.weight,
            self.plan,
        )
        return x + block.post_feedforward_layernorm(z)


qkv_module = qkv.dw


def run(reference, dest, *, model):
    if dest.exists():
        raise FileExistsError(dest)
    ref = full.report.read(reference)
    if ref["board"] != perf.job.board():
        raise ValueError("Different board")
    if model:
        control = reference.parent / "prenorm" / "model" / reference.name
        old = json.loads(control.read_text())
        if old["control"] != sha256(reference.read_bytes()).hexdigest():
            raise ValueError("Different layer reference")
        with (
            TemporaryDirectory() as tmp,
            patch.object(perf.layers, "CommonBlock", Block),
        ):
            out = Path(tmp) / "probe.json"
            full.run(reference, out)
            result = json.loads(out.read_text())
        if result["tokens"] != old["tokens"]:
            raise ValueError("Different token stream")
        for mode, r in result["models"].items():
            if any(
                r[key] != old["models"][mode][key] for key in ("init", "rng", "plans")
            ):
                raise ValueError(
                    "Different schedule, initial parameters or random stream"
                )
        result["setup"].update(
            dest=str(dest), qkv="recompute_in_dw_pack", situ="prenorm"
        )
        result["qkv_reference"] = sha256(control.read_bytes()).hexdigest()
    else:
        result = {
            "board": ref["board"],
            "control": sha256(reference.read_bytes()).hexdigest(),
            "models": {mode: stage(ref, mode) for mode in ref["models"]},
        }
    result["situ_source"] = source()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--model", action="store_true")
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest, model=args.model)
