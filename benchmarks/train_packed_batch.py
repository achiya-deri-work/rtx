"""Matched masked 1B encoder training at fixed per-expert loads.

Run one arm on a single visible GPU. Use the verified train_packed_1b
input directory for --work. Set RTX_ROUTING_HARD_CACHE_ENTRIES=32 before
importing RTX to keep all twelve layer plans for training and validation.
An example for a fresh output root is

    RTX_ROUTING_HARD_CACHE_ENTRIES=32 CUDA_VISIBLE_DEVICES=0 python -m \
        benchmarks.train_packed_batch 1024 --work "$WORK" --root "$RUN" \
        --revision "$(git rev-parse HEAD)"

Each arm sees 9,996 groups of 25 complete 512-token sequences.
The validation batches stay identical. The 1,536 and 2,048 arms split
the MXFP8 attention core into independent groups of complete sequences.
"""

import argparse
import json
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path
from types import MethodType

import torch

from rtx import _mxfp8_cute as mx
from rtx.optim._prenorm import rmsnorm_linear
from rtx.routing_workspace import serial_routing_workspace

from . import train_packed_1b as base

ARM = "nv_norm_mxattn"
LOADS = (512, 1024, 1536, 2048)
BASE_STEPS = base.STEPS // 12 * 12
TOKENS = BASE_STEPS * base.T


def rebatch(data, load, base_steps=BASE_STEPS):
    """Group complete source batches, preserving the order of supervised rows."""
    if load not in LOADS or base_steps % (load // 512):
        raise ValueError("Expected a supported load and an integral batch count")
    group = load // 512
    rows = base_steps // group
    ids, idx, labels = (a[:base_steps] for a in data)
    assert ids.shape == (base_steps, base.T) and idx.shape == labels.shape
    # Positions can exceed int16 at the two widest loads.
    offsets = torch.arange(group, device=idx.device, dtype=torch.int32) * base.T
    columns = idx.reshape(rows, group, -1).int() + offsets[:, None]
    return (
        ids.reshape(rows, group * base.T).clone(),
        columns.flatten(1),
        labels.reshape(rows, -1).clone(),
    )


def wide_attention(self, x, cu, sin, cos):
    """Split just the independent attention problems at complete sequences.

    The native MXFP8 core accepts up to 64 sequences. Both linear layers
    and all router and expert operations still use the full batch.
    """
    a = self.attn
    qkv = rmsnorm_linear(x, a, self.pre.weight, self.pre.eps)
    results = []
    for start in range(0, len(x), 50 * 512):
        chunk = qkv[start : start + 50 * 512]
        # The ragged smoke workload also ends each group at a known
        # token boundary, but positions and offsets vary within each group.
        offsets = cu[: len(chunk) // 512 + 1]
        bound = getattr(self, "ragged_bound", 512)
        if bound != 512:
            offsets = cu[start // 512 : (start + len(chunk)) // 512 + 1] - start
        results.append(
            mx._apply(
                *(t.view(len(chunk), -1, 64) for t in chunk.chunk(3, -1)),
                offsets,
                bound,
                0,
                False,
                a.eps,
                self.plan,
                None,
                0,
                a.qk_weight,
                a.log_gain,
                sin[start : start + len(chunk)],
                cos[start : start + len(chunk)],
            )
        )
    out = results[0] if len(results) == 1 else torch.cat(results, dim=0)
    return a.out_proj(out.flatten(1))


def joint_attention(self, x, cu, sin, cos):
    """One QKV adjoint allocation across complete 50-sequence groups."""
    from rtx._mxfp8_cute_batch import grouped_qkv

    group = 50 * 512
    if len(x) < group or len(x) % group:
        return wide_attention(self, x, cu, sin, cos)
    a = self.attn
    qkv = rmsnorm_linear(x, a, self.pre.weight, self.pre.eps)
    out = grouped_qkv(qkv.view(len(x), -1, 64), a.qk_weight, a.log_gain,
                      sin[:group], cos[:group], cu[:51], 512, a.eps, self.plan)
    return a.out_proj(out.flatten(1))


def tables(size):
    pos = torch.arange(size, device="cuda") % 512
    angle = pos[:, None] * (10000.0 ** (-torch.arange(32, device="cuda").float() / 32))
    cu = torch.arange(math.ceil(size / 512) + 1, device="cuda", dtype=torch.int32) * 512
    cu[-1] = size
    return cu, angle.sin(), angle.cos()


def train(work, root, load, revision, *, stage_inputs=False, serial_routing=False, save_tokens=False,
          sinkhorn_history="full"):
    with serial_routing_workspace() if serial_routing else nullcontext():
        _train(work, root, load, revision, stage_inputs, serial_routing, save_tokens, sinkhorn_history)


def _train(work, root, load, revision, stage_inputs, serial_routing, save_tokens, sinkhorn_history):
    folder = root / str(load)
    folder.mkdir(parents=True)
    meta = json.loads((work / "common.json").read_text())
    size = load * base.E // 4
    steps = TOKENS // size
    manifest = {
        "load": load,
        "batch_tokens": size,
        "steps": steps,
        "tokens": TOKENS,
        "sequences": BASE_STEPS * base.B,
        "targets": BASE_STEPS * base.B * 77,
        "split_sequences": 0,
        "arm": ARM,
        "lr": 3e-4,
        "init": meta["init"],
        "train": meta["train"],
        "val": meta["val"],
        "revision": revision,
        "stage_inputs": stage_inputs,
        "serial_routing": serial_routing,
        "save_tokens": save_tokens,
        "sinkhorn_history": sinkhorn_history,
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
    }
    base.write(folder / "manifest.json", manifest)
    model = base.build(ARM)
    for layer in model.layers:
        layer.ffn.router.sinkhorn_history = sinkhorn_history
    state = torch.load(
        work / "init.pt", map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(state, strict=True)
    assert base.digest(*model.state_dict().values()) == meta["init"]
    del state
    if size > 64 * 512:
        for layer in model.layers:
            if size == 100 * 512:
                # The core sees 50 complete sequences per launch even though
                # the optimizer and projection operate on the full batch.
                layer.plan = tuple(mx.native_plan(64, True, hk=16, hq=16, bound=512, batch=50))
                layer.attention = MethodType(joint_attention, layer)
            else:
                layer.attention = MethodType(wide_attention, layer)
    data = rebatch(base.inputs(work, meta, "train", host=stage_inputs), load)
    val = base.inputs(work, meta, "val")
    tab, valtab = tables(size), base.tables()
    base.log(folder, event="verified", **manifest)
    opt = base.bind(model, ARM, root, saved_input="token" if save_tokens else "slot")
    x = torch.randn(
        size, base.D, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    for layer in model.layers:
        opt.autotune_(lambda layer=layer, x=x: layer(x, *tab))
    del x
    base.write(
        folder / "plans.json",
        {
            "gram": opt.gram_results,
            "training": opt.tuning_results,
            "muon": opt.muon_results,
            "storage": opt.packed_weights(),
        },
    )

    def objective(ids, idx, labels):
        h = model.embed(ids)
        for layer in model.layers:
            h = layer(h, *tab)
        return base.head(model, h, idx, labels)

    compiled = torch.compile(
        objective, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    apply = base.capture_training(opt, compiled, data)
    torch.manual_seed(933)

    # Validation always uses the original 25 complete sequences and the
    # original pooled quotas. Capture once on the same stream as warmup.
    check_args = [x[0].long().clone() for x in val]

    def check_batch():
        ids, idx, labels = check_args
        h = model.embed(ids)
        for layer in model.layers:
            h = layer(h, *valtab)
        return torch.stack(base.head(model, h, idx, labels))

    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        first = check_batch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = check_batch()
        graph.replay()
        torch.testing.assert_close(first, result, rtol=1e-6, atol=0)

    @torch.no_grad()
    def validate(step):
        metrics = []
        with torch.random.fork_rng(devices=[0]):
            for i in range(base.VAL):
                for arg, column in zip(check_args, val, strict=True):
                    arg.copy_(column[i])
                graph.replay()
                metrics.append(result.clone())
            loss, acc = torch.stack(metrics).mean(0).tolist()
        if not math.isfinite(loss + acc):
            raise FloatingPointError(step)
        base.log(
            folder,
            event="validation",
            step=step,
            tokens=step * size,
            val_loss=loss,
            val_accuracy=acc,
        )

    validate(0)
    torch.cuda.reset_peak_memory_stats()
    window = []
    start = time.perf_counter()
    with (folder / "steps.csv").open("x", buffering=1) as f:
        print("step,tokens,loss,accuracy,norm,clip,seconds,repairs", file=f)
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            metrics = apply(data, step - 1)
            opt.step(max_grad_norm=1.0)
            values = torch.cat(
                (metrics, opt.last_grad_norm.view(1), opt._clip.view(1))
            ).tolist()
            elapsed = time.perf_counter() - t0
            if not all(map(math.isfinite, values)):
                raise FloatingPointError((step, values))
            if step == 1:
                opt.capture_step_()
            else:
                window.append(elapsed)
            print(
                step, step * size, *values, elapsed, opt.expert_repairs, sep=",", file=f
            )
            if step == 1 or step % 50 == 0 or step == steps:
                base.log(
                    folder,
                    event="train",
                    step=step,
                    tokens=step * size,
                    loss=values[0],
                    accuracy=values[1],
                    norm=values[2],
                    clip=values[3],
                    tok_s=size * len(window) / sum(window) if window else None,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    repairs=opt.expert_repairs,
                )
                window.clear()
            if (step * size) % (300 * base.T) == 0 or step == steps:
                validate(step)
    if shutil.disk_usage(folder).free > 14 * 2**30:
        base.save_checkpoint(folder, model, opt, steps, ARM, work)
    base.write(
        folder / "done.json",
        {
            "step": steps,
            "tokens": steps * size,
            "elapsed": time.perf_counter() - start,
            "checkpoint": (folder / "checkpoint.pt").is_file(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("load", type=int, choices=LOADS)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--stage-inputs", action="store_true")
    parser.add_argument("--serial-routing", action="store_true")
    parser.add_argument("--save-tokens", action="store_true")
    parser.add_argument("--sinkhorn-history", choices=("full", "factors"), default="full")
    args = parser.parse_args()
    torch._dynamo.config.recompile_limit = 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        train(
            args.work, args.root, args.load, args.revision,
            stage_inputs=args.stage_inputs,
            serial_routing=args.serial_routing,
            save_tokens=args.save_tokens,
            sinkhorn_history=args.sinkhorn_history,
        )
