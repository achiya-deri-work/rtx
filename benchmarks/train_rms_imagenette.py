"""Fit the compiled RMSNorm and saved MXFP8 SwiGLU packed ViT."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import rtx
from rtx.mlp import _parse
from benchmarks.train_packed_imagenette import B, DEPTH, T, W, Images, ViT, backend_api, capture, evaluate, optimizer, stage
from benchmarks.compiled_packed_imagenette import OPTIONS, build, register_fa4


def tune(root, tokens):
    torch.manual_seed(913)
    x = torch.randn(tokens, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer = rtx.MXFP8MLP(W, 2 * W, device="cuda", backward_state="mxfp8")
    layer.autotune_(x, measurement_mode="outer_capture", output_dir=root / f"search-{tokens}",
                    tuning_policy=rtx.AutotunePolicy(max_trials=12, allow_bf16_dw=False))
    config, precision = layer.policy_for(x)
    assert precision == "mxfp8"
    with (root / f"plan-{tokens}.json").open("x") as f:
        json.dump(config.to_dict(), f, sort_keys=True, indent=2)


def initial_stats(model):
    digest = hashlib.sha256()
    stats = {}
    for name, p in model.named_parameters():
        x = p.detach().cpu()
        digest.update(x.numpy().tobytes())
        if x.ndim != 2:
            continue
        bound = .04 / math.sqrt(2 * DEPTH) if name.endswith(("out_proj.weight", "mlp.down_weight")) else .04
        if x.dtype != torch.float32 or x.abs().max() > bound + 1e-8:
            raise ValueError(f"Bad initialization for {name}")
        stats[name] = dict(std=x.std().item(), max_abs=x.abs().max().item())
    return digest.hexdigest(), stats


def train(args, images, reference, fa, seed):
    root = args.output / f"{args.arm}-{seed}"
    root.mkdir(exist_ok=False)
    plan = (args.output / f"plan-{T}.json").read_text()
    torch.manual_seed(seed)
    master = ViT(_parse(plan))
    initial, stats = initial_stats(master)
    master.cuda()
    lr = torch.zeros((), device="cuda")
    opt = optimizer(master, lr)
    # Allocate fused AdamW's moments and step counters before capture.
    for p in master.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for state in opt.state.values():
        state["step"].zero_()
    steps = args.epochs * (len(images.index["train"]) // B)
    warmup = max(1, steps // 10)
    lr.fill_(args.lr / warmup)
    use_fa = args.arm == "bf16"
    inputs = tuple(t.clone() for t in images.batch(*next(images.epoch(seed))[:3]))
    print("compiling", args.arm, seed, flush=True)
    restore, graph, result, check, model = build(
        None, inputs, fa if use_fa else None, reference if use_fa else None, fresh=(master, opt))
    controls = check()
    restore()
    with torch.no_grad():
        validation = capture(lambda: model(inputs, reference if use_fa else None, bf16_stream=True))
    meta = dict(task="imagenette_rms_swiglu", steps=steps, seed=seed, batch=B, tokens=T, depth=DEPTH,
                lr=args.lr, corpus_sha256=images.index["pixels"],
                plan_sha256=hashlib.sha256(plan.encode()).hexdigest(),
                source=hashlib.sha256(b"".join(Path(__file__).with_name(f"{p}.py").read_bytes() for p in
                    ("train_rms_imagenette", "train_packed_imagenette", "compiled_packed_imagenette"))).hexdigest())
    state = dict(meta=meta, initial=initial, init_stats=stats, arm=args.arm, controls=controls,
                 gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=str(torch.__version__),
                 parameters=sum(p.numel() for p in master.parameters()), curve=[])
    print("ready", seed, state["parameters"], controls, flush=True)
    digest = hashlib.sha256()
    step = 0
    for epoch in range(1, args.epochs + 1):
        metrics = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for row in images.epoch(seed * 10000 + epoch):
            step += 1
            ids, slot, aug, _ = row
            digest.update(ids.tobytes() + bytes([slot]) + aug.tobytes())
            stage(inputs, images, row)
            phase = max(0., (step - warmup) / (steps - warmup))
            lr.fill_(args.lr * min(step / warmup, 1.) * (.55 + .45 * math.cos(math.pi * phase)))
            graph.replay()
            metrics.append(torch.stack((result[0], result[2])))
        metrics = torch.stack(metrics).cpu()
        seconds = time.perf_counter() - start
        if not torch.isfinite(metrics).all():
            raise ArithmeticError("Nonfinite training loss or gradients")
        if not torch.stack([s["step"] == step for s in opt.state.values()]).all():
            raise RuntimeError("AdamW step counters disagree with completed updates")
        native = evaluate(inputs, images, validation)
        rec = dict(step=step, digest=digest.hexdigest(), seconds=seconds,
                   train_loss=metrics[:, 0].mean().item(), grad_median=metrics[:, 1].median().item(),
                   grad_p99=metrics[:, 1].quantile(.99).item(), native=native)
        state["curve"].append(rec)
        print(seed, epoch, rec, flush=True)
        (root / "progress.json").write_text(json.dumps(state, allow_nan=False))
    with torch.no_grad():
        common = native if use_fa else evaluate(inputs, images, capture(
            lambda: model(inputs, reference, bf16_stream=True)))
    tensors = list(master.parameters()) + [t for s in opt.state.values() for t in s.values()]
    if not torch.stack([t.isfinite().all() for t in tensors]).all():
        raise ArithmeticError("Nonfinite model or AdamW state")
    for w, p in zip(model.parameters(), master.parameters(), strict=True):
        torch.testing.assert_close(w, p.to(w.dtype), atol=0, rtol=0)
    state.update(native=native, common=common, stream=digest.hexdigest())
    saved = opt.state_dict()
    for group in saved["param_groups"]:
        group["lr"] = lr.item()
    torch.save(dict(meta=meta, model=master.state_dict(), optimizer=saved,
                    mlp_config=json.loads(plan)), root / "final.pt")
    (root / "result.json").write_text(json.dumps(state, allow_nan=False))
    print("done", args.arm, seed, native, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--fa4-source", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", type=int, choices=(T, 14176, 32768, 65536))
    mode.add_argument("--arm", choices=("bf16", "mxfp8"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[913, 914])
    parser.add_argument("--lr", type=float, default=.00035)
    options = parser.parse_args()
    options.output.mkdir(exist_ok=True, parents=True)
    if options.tune:
        tune(options.output, options.tune)
    else:
        if not options.data or not options.fa4_source or options.epochs < 1:
            parser.error("Training requires --data, --fa4-source and positive epochs")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with torch.cuda.stream(torch.cuda.Stream()):
            native_fa, _ = backend_api("fa4", options)
            wrapped = register_fa4()
            data = Images(options.data)
            for trial in options.seeds:
                train(options, data, native_fa, wrapped, trial)
