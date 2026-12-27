"""Matched 1B masked-byte MoE study. Each process owns one CUDA device."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import rtx
from rtx.experimental_situ_step import _MXStep
from rtx.optim._layers import Gated

from .e32_masked import corrupt
from .packed_training_models import MODELS, Encoder

SPEC = MODELS["moe1b"]
D, DEPTH, H, E, SHARED, B = SPEC
T = B * 512
STEPS, VAL, SEED = 10000, 16, 742
FUSED_PAIR = ("nv_norm_mxattn", "mx_norm")
MX_ARMS = ("mx", "mx_norm")
ARMS = ("nv", "mx", "nv_norm", "nv_mxattn", *FUSED_PAIR)
CORPUS = Path("training_data/tinystories-train-00000.byte_tokens.npy")


def digest(*values):
    h = hashlib.sha256()
    for x in values:
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(x)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


def build(arm):
    torch.manual_seed(SEED)
    nv = arm not in MX_ARMS
    model = Encoder(
        SPEC, "nv" if nv else "mx", {"autotune": "off"}, ("native", "dual") if nv else ("native",)
    )
    for layer in model.layers:
        layer.bf16_core = arm in ("nv", "nv_norm")
        layer.fused_pre = arm == "nv_norm" or arm in FUSED_PAIR
        layer.fused_rotary = True
    return model


def prepare(root):
    raw = np.load(CORPUS, mmap_mode="r")
    assert len(raw) >= (STEPS + VAL) * T
    meta = {
        "seed": SEED,
        "spec": SPEC,
        "steps": STEPS,
        "train_seed": 8000 + SEED,
        "val_seed": 19873,
        "corpus": str(CORPUS),
    }
    for split, arr in (("train", raw[: STEPS * T]), ("val", raw[-VAL * T :])):
        data = corrupt(arr.reshape(-1, B, 512), meta[split + "_seed"])
        ids, targets = data[:, 0].reshape(-1, T), data[:, 1].reshape(-1, T)
        idx = np.nonzero(targets >= 0)[1].reshape(len(data), B * 77)
        labels = np.take_along_axis(targets, idx, axis=1)
        batch = [torch.from_numpy(a.astype(np.int16)) for a in (ids, idx, labels)]
        torch.save(batch, root / (split + ".pt"))
        meta[split] = {
            "raw": digest(arr),
            "batch": digest(*batch),
            "mask": digest(batch[1]),
            "targets": labels.size,
        }
        del ids, targets, data
    model = build("nv")
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    meta["params"] = sum(p.numel() for p in model.parameters())
    meta["active"] = meta["params"] - (E - 4) * 3 * H * D * DEPTH
    meta["init"] = digest(*state.values())
    torch.save(state, root / "init.pt")
    write(root / "common.json", meta)
    print(meta, flush=True)


class MXSiTU:
    """Use the existing SiTU MXFP8 adjoint with the optimizer's two weight layouts."""

    def __init__(self, unit):
        self.u = unit

    def run(self, x, key, route):
        return _MXStep.apply(x, *self.u.edges, *route, key, *self.u.data)

    def routed(self, x, route):
        plan = self.u.search.select(self.u, x, self.u.key, self.run, route)
        return self.run(x, plan, route)


def bind(model, arm, work, *, saved_input="slot"):
    opt = rtx.optim.Muon(
        model,
        weight_storage="mxfp8" if arm in MX_ARMS else "nvfp4",
        qkv_mode="head",
        lr=3e-4,
        weight_decay=0.01,
        autotune="balanced",
        autotune_cache_dir=work / ("mx-situ-cache" if arm in MX_ARMS else "nv-cache"),
    )
    if arm not in MX_ARMS:
        opt.enable_delayed_experts_(saved_input=saved_input)
    else:
        for layer in model.layers:
            m = layer.ffn
            m._rtx_routed = MXSiTU(m._rtx_routed)
            shared = m.shared_gate_up[0]
            g = shared._rtx_shared
            shared._rtx_shared = Gated(
                g.gate, g.down, "situ", SimpleNamespace(beta=4.0, linear_beta=25.0)
            )
            del g.gate.consumer_edges
            g.gate.data = g.gate.pack(opt._slots[g.gate.edge].master.bfloat16())
    return opt


def inputs(work, meta, key, *, host=False):
    values = torch.load(work / (key + ".pt"), weights_only=True)
    assert digest(*values) == meta[key]["batch"]
    return tuple(values) if host else tuple(t.cuda() for t in values)


def tables():
    angle = (torch.arange(T, device="cuda") % 512)[:, None] * (
        10000.0 ** (-torch.arange(32, device="cuda").float() / 32)
    )
    return torch.arange(0, T + 1, 512, device="cuda", dtype=torch.int32), angle.sin(), angle.cos()


def head(m, x, idx, labels):
    hidden = m.norm(x.index_select(0, idx).float()).bfloat16()
    logits = F.linear(hidden, m.embed.weight[:257]).float()
    return F.cross_entropy(logits, labels), (logits.argmax(1) == labels).float().mean()


def setup(work, arm, folder):
    meta = json.loads((work / "common.json").read_text())
    m = build(arm)
    state = torch.load(work / "init.pt", map_location="cpu", weights_only=True, mmap=True)
    m.load_state_dict(state, strict=True)
    assert digest(*m.state_dict().values()) == meta["init"]
    del state
    train = inputs(work, meta, "train")
    val = inputs(work, meta, "val")
    tab = tables()
    print("verified", meta["init"], meta["train"]["batch"], flush=True)
    opt = bind(m, arm, work)
    print("bound", arm, flush=True)
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for layer in m.layers:
        opt.autotune_(lambda layer=layer, x=x: layer(x, *tab))
    del x
    opt.zero_grad(set_to_none=True)
    print("tuned", flush=True)
    write(
        folder / "plans.json",
        {"gram": opt.gram_results, "tuning": opt.tuning_results, "storage": opt.packed_weights()},
    )
    write(
        folder / "manifest.json",
        dict(
            **meta,
            arm=arm,
            device=str(torch.cuda.get_device_properties(0).uuid),
            torch=str(torch.__version__),
            core="bf16" if m.layers[0].bf16_core else "mxfp8",
            producer=m.layers[0].fused_pre,
            activation="SiTU",
            lr=3e-4,
            weight_decay=0.01,
            clip=1.0,
            qkv_mode="head",
            optimizer="rtx.optim.Muon",
            seed_cuda=933,
        ),
    )
    def objective(ids, idx, labels):
        h = m.embed(ids)
        for layer in m.layers:
            h = layer(h, *tab)
        return head(m, h, idx, labels)

    compiled = torch.compile(
        objective, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )

    apply = capture_training(opt, compiled, train)
    torch.manual_seed(933)
    # Keep compiled training callable and buffers alive throughout graph replay.
    return m, opt, train, val, tab, apply, compiled


def capture_training(opt, compiled, train):
    staged = train[0].device.type == "cpu"
    if staged:
        # Only one pinned batch. The captured inputs already own the device
        # storage. Fence the DMA before the host writes the next batch.
        host = [torch.empty_like(a[0], dtype=torch.long, pin_memory=True) for a in train]
        args = [a[0].to(device="cuda", dtype=torch.long) for a in train]
        copied = torch.cuda.Event()
    else:
        args = [a[0].long().clone() for a in train]

    def fb():
        opt.zero_grad(set_to_none=True)
        loss, acc = compiled(*args)
        loss.backward()
        return torch.stack((loss.detach(), acc.detach()))

    for _ in range(2):
        check = fb()
        print("warm", check.tolist(), flush=True)
        assert torch.isfinite(check).all()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        metrics = fb()

    def apply(data, index):
        if staged:
            copied.synchronize()
            for a, buf, t in zip(args, host, data, strict=True):
                buf.copy_(t[index])
                a.copy_(buf, non_blocking=True)
            copied.record()
        else:
            for a, t in zip(args, data, strict=True):
                a.copy_(t[index])
        graph.replay()
        return metrics.clone()

    return apply


def stats(x):
    # One row per logical matrix or activation group.
    x = x.detach().float()
    mean = x.mean(1)
    sq = x.square()
    energy = sq.mean(1)
    rms = energy.sqrt()
    return torch.stack(
        (
            mean,
            rms,
            x.amin(1),
            x.amax(1),
            (x == 0).float().mean(1),
            sq.square().mean(1) / energy.square().clamp_min(1e-37),
        ),
        1,
    )


def cos(a, b):
    return F.cosine_similarity(a, b, dim=1, eps=1e-30)


def split(name, p, x):
    if "gate_up" in name:
        return x.reshape(-1, 2, H * D).flatten(0, 1)
    if p.ndim == 3:
        return x.flatten(1)
    if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
        return x.view(D // 64, -1)
    return x.reshape(1, -1)


def master(opt, p):
    return opt.state.get(p, {}).get("master", p).detach()


@torch.no_grad()
def step_metrics(m, opt, old):
    out = {}
    for name, p in m.named_parameters():
        if p.grad is None:
            raise RuntimeError(f"Missing gradient {name}")

        def parts(x, name=name, p=p):
            return split(name, p, x).float()

        weight = parts(old[p])
        delta = parts(master(opt, p)) - weight
        grad = parts(p.grad)
        st = opt.state[p]
        is_muon = "momentum_buffer" in st
        moment = parts(st["momentum_buffer" if is_muon else "exp_avg"])
        # Remove decoupled decay. Muon's lookahead uses the newly updated EMA.
        direction = -(delta + weight * (3e-4 * 0.01))
        clipped = grad * opt._clip
        source = 0.95 * moment + 0.05 * clipped if is_muon else moment
        sample = slice(0, None, max(1, grad.size(1) // 256))
        out[name] = {
            "shape": list(p.shape),
            "muon": is_muon,
            "weight": stats(weight),
            "grad": stats(grad),
            "moment": stats(moment),
            "delta": stats(delta),
            "update": stats(direction),
            "clipped_rms": clipped.norm(dim=1) / math.sqrt(grad.size(1)),
            "relative": delta.norm(dim=1) / weight.norm(dim=1).clamp_min(1e-20),
            "cos_update_grad": cos(direction, grad),
            "cos_update_ema": cos(direction, moment),
            "cos_update_lookahead": cos(direction, source),
            "gain": direction.norm(dim=1) / source.norm(dim=1).clamp_min(1e-20),
            "samples": torch.stack([a[:, sample][:, :256] for a in (grad, moment, direction)], 1),
        }
    return out


def inspect_batch(m, val, tab):
    # Independent held-out probe. autograd.grad never writes the captured .grad buffers.
    ids, idx, labels = [a[0].long() for a in val]
    features = {}
    routes = []
    h = m.embed(ids)
    for i, layer in enumerate(m.layers):

        def tap(label, y, i=i):
            features[f"{i}.{label}"] = y
            return y

        tap("input", h)
        x = h if layer.fused_pre else layer.pre(h.float()).bfloat16()
        att = tap("attention", layer.attention(x, *tab))
        h = tap("post_attention", h + att)
        z = tap("moe_input", layer.mid(h.float()).bfloat16())
        ffn = layer.ffn
        route = ffn.router(z)
        tap("dispatch", route[1])
        routes.append((route[2] // route[0].size(1)).to(torch.int16))
        routed = tap("routed", ffn._rtx_routed.routed(z, route))
        shared = tap("shared", ffn.shared_gate_up[0]._rtx_shared(z))
        moe = tap("moe", (routed + shared.float()).bfloat16())
        h = h + moe
    loss, acc = head(m, h, idx, labels)
    gradients = torch.autograd.grad(loss, tuple(features.values()))
    out = {}
    for (name, y), grad in zip(features.items(), gradients, strict=True):

        def summarize(t, name=name):
            t = t.detach().float()
            if name.endswith(".dispatch"):
                return stats(t.reshape(E, -1))
            return stats(t.reshape(-1, D // 64, 64).transpose(0, 1).reshape(D // 64, -1))

        out[name] = {"value": summarize(y), "gradient": summarize(grad)}
    return {
        "activations": out,
        "expert_ids": torch.stack(routes),
        "loss": float(loss.detach()),
        "acc": float(acc),
    }


def save_checkpoint(folder, m, opt, step, arm, work):
    # Store owned parameters once, as FP32 masters. Ordinary parameters include
    # FP32 norms and trainable routing state, required alongside Adam's moments.
    remaining = {k: p.detach() for k, p in m.named_parameters() if p not in opt._slots}
    record = {
        "arm": arm,
        "init": json.loads((work / "common.json").read_text())["init"],
        "step": step,
        "rng": torch.cuda.get_rng_state(),
        "cpu_rng": torch.get_rng_state(),
        "ordinary": remaining,
        "optimizer": opt.state_dict(),
    }
    tmp = folder / "checkpoint.tmp"
    with tmp.open("wb") as f:
        torch.save(record, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(folder / "checkpoint.pt")


def log(folder, **data):
    data["time"] = time.time()
    line = json.dumps(data, allow_nan=False)
    with (folder / "metrics.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def save_probe(folder, step, result):
    tmp = folder / "probe.tmp"
    torch.save(result, tmp)
    tmp.replace(folder / f"probe-{step:05d}.pt")


def run(work, root, arm, limit, restore):
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=bool(restore))
    m, opt, train, val, tab, apply, _compiled = setup(work, arm, folder)
    start = 0
    if restore:
        record = torch.load(restore, map_location="cpu", weights_only=True, mmap=True)
        assert (
            record["arm"] == arm
            and record["init"] == json.loads((work / "common.json").read_text())["init"]
        )
        with torch.no_grad():
            for k, p in m.named_parameters():
                if p not in opt._slots:
                    p.copy_(record["ordinary"][k])
        opt.load_state_dict(record["optimizer"])
        torch.cuda.set_rng_state(record["rng"])
        torch.set_rng_state(record["cpu_rng"])
        start = record["step"]
        del record

    def validate(step, probe):
        with torch.random.fork_rng(devices=[0]):
            sample = torch.stack([apply(val, i) for i in range(VAL)])
            loss, acc = sample.mean(0).tolist()
            info = {"val_loss": loss, "val_accuracy": acc}
            if probe:
                result = inspect_batch(m, val, tab)
                info.update(probe_loss=result["loss"], probe_accuracy=result["acc"])
                save_probe(folder, step, result)
            log(folder, event="validation", step=step, **info)

    control = arm in ("nv", "mx", *FUSED_PAIR)
    if not start:
        validate(0, control)
    step_clock = time.perf_counter()
    times = []
    for step in range(start + 1, limit + 1):
        diag = control and (step in (1, 50, 100) or step % 500 == 0)
        if diag:
            old = {p: master(opt, p).clone() for p in m.parameters()}
        metrics = apply(train, step - 1)
        opt.step(max_grad_norm=1.0)
        if step == start + 1:
            opt.capture_step_()
            assert all(
                v.dtype == torch.float32
                for st in opt.state.values()
                for v in st.values()
                if torch.is_tensor(v)
            )
        row = torch.cat((metrics, opt.last_grad_norm.reshape(1), opt._clip.reshape(1))).tolist()
        elapsed = time.perf_counter() - step_clock
        if not all(map(math.isfinite, row)):
            raise FloatingPointError((arm, step, row))
        if diag:
            summary = step_metrics(m, opt, old)
            del old
            tmp = folder / "update.tmp"
            torch.save({"step": step, "clip": row[-1], "matrices": summary}, tmp)
            tmp.replace(folder / f"update-{step:05d}.pt")
            del summary
        if not diag and step != start + 1:
            times.append(elapsed)
        with (folder / "steps.csv").open("a") as f:
            print(step, *row, elapsed, getattr(opt, "expert_repairs", 0), sep=",", file=f)
        if step == start + 1 or step % 50 == 0 or step == limit:
            log(
                folder,
                event="train",
                step=step,
                loss=row[0],
                accuracy=row[1],
                norm=row[2],
                clip=row[3],
                tok_s=T * len(times) / sum(times) if times else None,
                repairs=getattr(opt, "expert_repairs", 0),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            times.clear()
        if step % 250 == 0 or step == limit or diag:
            validate(step, diag)
        if step % 1000 == 0 or step == limit:
            path = folder if step == limit else work / arm
            path.mkdir(exist_ok=True)
            save_checkpoint(path, m, opt, step, arm, work)
            log(folder, event="checkpoint", step=step, path=str(path / "checkpoint.pt"))
        step_clock = time.perf_counter()
    write(folder / "done.json", {"step": limit, "arm": arm})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=STEPS)
    parser.add_argument("--restore", type=Path)
    args = parser.parse_args()
    assert 0 < args.limit <= STEPS
    torch._dynamo.config.recompile_limit = 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(args.work, args.root, args.arm, args.limit, args.restore)
