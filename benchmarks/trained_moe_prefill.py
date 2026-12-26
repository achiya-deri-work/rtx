"""Trained E32 complete prefill with both packed policies and a BF16 reference."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import rtx

from . import eden_transfer as setup
from . import evaluate_eden_transfer as ev
from . import frozen_mx_shared, packed_transfer_mx
from . import profile_tail_updates as devices
from . import profile_trained_eden as prof

saved, exp = setup.saved, setup.exp
DEST = saved.OUT / "prefill"
MODES = ("nv", "mx", "hybrid", "bf16")
# The training archive predates RoPE table regeneration on module casts.
# Pin the checkpoint writer separately and require the current readouts to match.
ORIGIN = "83487208a07966c12d4f743204a1f10fcfd92c54f75b484d8156fe851f593a18"
RECIPE = "e7ae0637581df1e9b0ca3bd36a1279af3731737c9b48e17e43c62d9d9c952183"


def source():
    h = sha256(saved.source().encode())
    for module in (setup, ev, prof, frozen_mx_shared, packed_transfer_mx, exp):
        h.update(Path(module.__file__).read_bytes())
    for name in (
        __file__,
        "rtx/_frozen_situ.py",
        "rtx/_inference.py",
        "rtx/_frozen_eden.py",
        "rtx/_moe_execution.py",
    ):
        h.update(Path(name).read_bytes())
    return h.hexdigest()


def load(a):
    seed = 712 - a.shard
    name, opt = "moe82", "muon"
    label = saved.key(name, opt, seed)
    log_path = saved.record_path(saved.OUT, name, opt, seed)
    log = json.loads(log_path.read_text())
    saved.checks.checked(log, name, opt, "fixed", seed)
    cold = json.loads(setup.setup_path(a, name).read_text())
    snap = torch.load(a.storage / f"{label}.pt", map_location="cpu", weights_only=True)
    meta = snap["meta"]
    if (
        meta != cold["meta"]
        or meta != json.loads((log_path.parent / f"{label}.json").read_text())
        or meta["source"] != ORIGIN
        or log["recipe_id"] != RECIPE
        or meta["board"] != saved.board()
        or meta["log"] != sha256(log_path.read_bytes()).hexdigest()
        or meta["key"] != label
        or meta["hash"] != saved.digest(snap["state"].values())
    ):
        raise ValueError("Changed training checkpoint")
    args = saved.matrix.parameters(saved.OUT / "train", name, opt, "fixed")
    ids = saved.matrix.make_ids(args, saved.TOKENS, False)

    class Built(Exception):
        pass

    model = None

    def construct(*args, **kwargs):
        nonlocal model
        _, model, _, init = saved.make_training_step(*args, **kwargs)
        if any(
            init[k] != log[k]
            for k in ("init_hash", "tokens_hash", "train_hash", "validation_hash")
        ):
            raise ValueError("Different initialization or validation split")
        raise Built

    with patch.object(saved.train, "make_training_step", construct):
        try:
            saved.train.run(args, seed, ids)
        except Built:
            pass
    model.load_state_dict(snap["state"], strict=True)
    if saved.digest(model.state_dict().values()) != meta["hash"]:
        raise ValueError("State changed at restore")
    return model.eval(), ids, cold


def prepare(session, model, mode, cache):
    if mode == "mx":
        return packed_transfer_mx.prepare(session, model, cache)
    return setup.prepare(session, model, "mx" if mode == "hybrid" else mode)


@torch.no_grad()
def verify_mx(model, packed, ids, *, shapes=setup.SHAPES, inputs=setup.inputs):
    from rtx.experimental_mxfp8_glu import saved_situ, saved_situ_experts

    from .compare_situ_mx import mx_experts

    # Check isolated adaptation at fixed post-norm inputs and assignments.
    src = model.layers[0].mlp
    mx = packed.layers[0].mlp
    for shape in shapes:
        x = inputs(ids, shape)
        hidden = model.layers[0].input_layernorm(model.embed_tokens(x)).reshape(-1, 768)
        route = src.router(hidden)
        # The training oracle saves gate/up for dW and therefore requires 32
        # physical rows. Keep the same 16 live slots in the smallest pool.
        cfg = mx_experts(1, route[0].shape[1])
        if route[0].shape[1] < 32:
            cfg = replace(cfg, prepared=replace(cfg.prepared, capacity_multiple=32))
        expected = saved_situ_experts(
            hidden,
            src.gate_up,
            src.down,
            route,
            config=cfg,
        )
        shared = saved_situ(
            torch.nn.functional.pad(hidden, (0, 0, 0, 8192 - len(hidden))),
            src.shared_gate_up,
            src.shared_down,
        )[: len(hidden)]
        y = (expected + shared.float()).bfloat16()
        for plan in packed_transfer_mx.PLANS:
            actual = mx.apply_plan(hidden, *route, plan)
            torch.testing.assert_close(actual, y, rtol=0, atol=0)
        print("BANK", shape, flush=True)


def check(a):
    model, ids, cold = load(a)
    with rtx.inference(policy=exp.POLICY, cache_dir=a.cache) as session:
        for mode in MODES:
            net = prepare(session, model, mode, a.cache)
            if mode == "mx":
                verify_mx(model, net, ids)
                for layer in net.layers:
                    layer.mlp.plans = {
                        n: packed_transfer_mx.PLANS[0] for n in (128, 512, 8192)
                    }
            for j, shape in enumerate(setup.SHAPES):
                if mode == "bf16":
                    for layer in net.layers:
                        layer.mlp.pool = shape[0] * shape[1]
                y = net(setup.inputs(ids, shape))
                if not torch.isfinite(y).all():
                    raise ValueError("Invalid logits")
                if mode in ("hybrid", "nv"):
                    old = cold["modes"]["nv" if mode == "nv" else "mx"]["calls"][j]
                    if exp.signature(y) != old["hash"]:
                        raise ValueError(("Changed archived logits", mode, shape))
                print("CHECKED", mode, shape, exp.signature(y)[:12], flush=True)


def profile(a):
    DEST.mkdir(parents=True, exist_ok=True)
    output = DEST / f"prefill{a.shard}.json"
    if output.exists():
        raise FileExistsError(output)
    model, ids, cold = load(a)
    prefix = cold["meta"]["key"]
    old = json.loads((a.out / f"quality-{prefix}.json").read_text())
    if old["meta"] != cold["meta"]:
        raise ValueError("Quality checkpoint mismatch")
    rows = {}
    models = {}
    graphs = {}
    captures = {}
    with rtx.inference(policy=exp.POLICY, cache_dir=a.cache) as session:
        for mode in MODES[:: 1 - 2 * a.shard]:
            net, prep = exp.elapsed(lambda m=mode: prepare(session, model, m, a.cache))
            models[mode] = net
            calls = []
            if mode == "mx":
                verify_mx(model, net, ids)
            for j, shape in enumerate(setup.SHAPES):
                if mode == "bf16":
                    for layer in net.layers:
                        layer.mlp.pool = shape[0] * shape[1]
                t = setup.inputs(ids, shape)
                y, first = exp.elapsed(lambda net=net, t=t: net(t))
                digest = exp.signature(y)
                if not torch.isfinite(y).all() or not y.equal(net(t)):
                    raise ValueError("Nonfinite or inconsistent eager readout")
                if mode in ("hybrid", "nv"):
                    ref = cold["modes"]["mx" if mode == "hybrid" else "nv"]["calls"][j]
                    if digest != ref["hash"] or tuple(ref["shape"]) != shape:
                        raise ValueError("Archived logits differ")
                calls.append({"shape": shape, "first_s": first, "hash": digest})
            if mode == "bf16":
                for layer in net.layers:
                    layer.mlp.pool = 8192
            scores = prof.ev.score(net, ids[saved.matrix.STEPS :])
            if mode != "mx":
                ref = old["scores"]["mx" if mode == "hybrid" else mode]
                if any(ref[k] != v for k, v in scores.items()):
                    raise ValueError(("Changed readout", mode))
            rows[mode] = {
                "prepare_s": prep,
                "bytes": exp.memory(net),
                "calls": calls,
                "scores": scores,
            }
            if mode == "mx":
                rows[mode]["plans"] = [
                    {n: asdict(p) for n, p in b.mlp.plans.items()} for b in net.layers
                ]
            print("READY", mode, scores["loss"], flush=True)
        signatures = prof.ev.cache_signature(a.cache)
        if not signatures:
            raise ValueError("Missing tuning records")
        with (
            patch.object(exp, "inputs", setup.inputs),
            patch.object(exp, "SHAPES", setup.SHAPES),
            patch.object(exp.snap.study, "STEPS", saved.matrix.STEPS),
        ):
            for shape in setup.SHAPES[:: 1 - 2 * a.shard]:
                n = shape[0] * shape[1]
                graphs[n] = {}
                captures[n] = {}
                for mode, net in models.items():
                    if mode == "bf16":
                        for layer in net.layers:
                            layer.mlp.pool = n
                    graph, rec = prof.capture(net, ids, shape)
                    if not 0 <= rec["eager_relative_l2"] < 0.4:
                        raise ValueError(("Invalid compiled result", mode, n, rec))
                    graphs[n][mode] = graph
                    captures[n][mode] = rec
                    print("CAPTURED", n, mode, rec["eager_relative_l2"], flush=True)
        if prof.ev.cache_signature(a.cache) != signatures:
            raise ValueError("Unexpected tuning during compilation")
        before = devices.observe()
        timings = prof.timed(graphs, bool(a.shard))
        after = devices.observe()
        for n, group in graphs.items():
            for mode, (graph, _, out, _) in group.items():
                graph.replay()
                if exp.signature(out) != captures[n][mode]["hash"]:
                    raise ValueError("Output changed during timing")
    setup.write(
        output,
        {
            "source": source(),
            "meta": cold["meta"],
            "shard": a.shard,
            "policy": asdict(exp.POLICY),
            "modes": rows,
            "captures": captures,
            "timings": timings,
            "orders": prof.ORDERS,
            "replays": prof.REPS,
            "observations": signatures,
            "before": before,
            "after": after,
            "torch": str(torch.__version__),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("storage", type=Path)
    p.add_argument("--shard", type=int, required=True, choices=(0, 1))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    a.out = saved.OUT
    a.cache = a.storage / f"prefill-cache{a.shard}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        if a.check:
            check(a)
        else:
            profile(a)


if __name__ == "__main__":
    main()
