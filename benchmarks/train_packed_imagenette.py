"""Matched packed image classification pilot on two attention backends."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import rtx
from benchmarks.bench_rtx_fa4 import backend_api

B, T, D, H, DEPTH, PATCH, MAX = 16, 16384, 64, 8, 6, 8, 4096
W = D * H
CONFIG = rtx.MXFP8AttentionConfig(qkv_projection="combined")
SHAPES = {
    "mixed": [(16, 16), (24, 24), (32, 32), (40, 40), (48, 48), (20, 20), (28, 28), (32, 39)] * 2,
    "compact": [(28, 32), (36, 32)] * 8,
    "tails": [(31, 33), (25, 41)] * 8,
    "outlier": [(64, 64)] + [(32, 32)] * 4 + [(24, 32)] * 8 + [(20, 32), (24, 32), (20, 32)],
}


def layout(shapes):
    lengths = [h * w for h, w in shapes]
    if not lengths or any(min(h, w) <= 0 for h, w in shapes) or max(lengths) > MAX:
        raise ValueError("expected nonempty grids within the sequence bound")
    batch = len(shapes)
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    owner = torch.arange(batch).repeat_interleave(torch.tensor(lengths))
    pool = F.one_hot(owner, batch).T.float() / torch.tensor(lengths).view(-1, 1)
    # Split each rotary half across y and x. Positions restart for each image.
    coords = torch.cat([torch.cartesian_prod(torch.arange(h), torch.arange(w)) for h, w in shapes])
    freq = 10000. ** (-torch.arange(D//4) / (D//4))
    phase = (coords[:, :, None] * freq).flatten(1)
    delta = torch.cartesian_prod(torch.arange(PATCH), torch.arange(PATCH))
    grid = (coords[:, None, :] + (delta.float() + .5) / PATCH) / torch.tensor(shapes)[owner, None, :]
    return cu, phase.sin(), phase.cos(), pool, owner, grid


class Images:
    def __init__(self, root):
        self.index = json.loads((root / "index.json").read_text())
        pixels = np.load(root / "pixels.npy", mmap_mode="c")
        if hashlib.sha256(pixels).hexdigest() != self.index["pixels"]:
            raise ValueError("Image cache hash mismatch")
        self.images = torch.from_numpy(pixels).cuda()
        self.labels = torch.empty(len(pixels), device="cuda", dtype=torch.long)
        for split in ("train", "val"):
            rows = self.index[split]
            self.labels[[r[0] for r in rows]] = torch.tensor([r[1] for r in rows], device="cuda")
        rng = np.random.default_rng(1731)
        self.bank = []
        for _ in range(4):
            for shapes in SHAPES.values():
                order = [shapes[i] for i in rng.permutation(B)]
                self.bank.append(tuple(v.cuda() for v in layout(order)))
        self.mean = torch.tensor([.485, .456, .406], device="cuda")
        self.std = torch.tensor([.229, .224, .225], device="cuda")

    def batch(self, idx, slot, aug):
        ids = torch.as_tensor(idx, device="cuda", dtype=torch.long)
        cu, sin, cos, pool, owner, grid = self.bank[slot]
        # A vertical atlas lets one grid_sample emit differently sized images in patch order.
        atlas = self.images.index_select(0, ids).reshape(1, len(idx) * 320, 320, 3).permute(0, 3, 1, 2).float()
        a = torch.as_tensor(aug, device="cuda")
        scale, top, left, flip, brightness = a.unbind(-1)
        yy = grid[:, :, 0] * scale[owner, None] + top[owner, None]
        xx = grid[:, :, 1] * scale[owner, None] + left[owner, None]
        xx = torch.where(flip[owner, None] > .5, 1 - xx, xx)
        # Keep bilinear taps inside each source image, including upsampling at 512px.
        grid_xy = torch.stack(((xx * 319 + .5) / 320, (owner[:, None] + (yy * 319 + .5) / 320) / len(idx)), -1)
        rgb = F.grid_sample(atlas, (2 * grid_xy - 1)[None], align_corners=False)[0].permute(1, 2, 0)
        rgb = (rgb * (brightness[owner, None, None] / 255.) - self.mean) / self.std
        return rgb.flatten(1).bfloat16(), cu, sin, cos, pool, self.labels.index_select(0, ids)

    def epoch(self, seed, training=True):
        rng = np.random.default_rng(seed)
        ids = rng.permutation([r[0] for r in self.index["train" if training else "val"]])
        for start in range(0, len(ids), B):
            selected = ids[start:start+B]
            count = len(selected)
            if count < B:
                if training:
                    break
                selected = np.pad(selected, (0, B-count), mode="edge")
            if training:
                aug = rng.random((B, 5), dtype=np.float32)
                aug[:, 0] = .65 + .35 * aug[:, 0]
                aug[:, 1:3] *= 1 - aug[:, :1]
                aug[:, 4] = .8 + .4 * aug[:, 4]
                slot = int(rng.integers(len(self.bank)))
            else:
                aug = np.tile(np.array([1, 0, 0, 0, 1], dtype=np.float32), (B, 1))
                slot = (start // B) % len(self.bank)
            yield selected, slot, aug, count


def feature_norm(rms):
    return nn.RMSNorm(W, eps=1e-5) if rms else nn.LayerNorm(W)


class Block(nn.Module):
    def __init__(self, mlp_config=None):
        super().__init__()
        self.norm = feature_norm(mlp_config is not None)
        self.attn = rtx.MXFP8Attention(W).float()
        self.mid = feature_norm(mlp_config is not None)
        self.mlp = None
        if mlp_config is None:
            self.fc = nn.Linear(W, 3 * W, bias=False)
            self.down = nn.Linear(3 * W, W, bias=False)
        else:
            self.mlp = rtx.MXFP8MLP(W, 2 * W, activation="silu", backward_state="mxfp8",
                                    config=mlp_config).float()

    def forward(self, x, cu, sin, cos, backend):
        a = self.attn
        weights = tuple(p.weight.bfloat16() for p in (a.q_proj, a.k_proj, a.v_proj, a.out_proj))
        z = self.norm(x.float()).bfloat16()
        if backend is None:
            y = rtx.mxfp8_attention(z, *weights, head_dim=D, cu_seqlens=cu, max_seqlen=MAX,
                                    qk_weight=a.qk_weight, log_gain=a.log_gain, sin=sin, cos=cos, config=CONFIG)
        else:
            q, k, v = F.linear(z, torch.cat(weights[:3])).view(-1, 3, H, D).unbind(1)
            q, k = rtx.qknorm_rope_scale(q, k, a.qk_weight, a.log_gain, sin, cos, tuning_policy=False)
            z = backend(q, k, v, causal=False, scale=D**-.5, cu_seqlens_q=cu, cu_seqlens_k=cu,
                        max_seqlen_q=MAX, max_seqlen_k=MAX)
            y = F.linear(z.flatten(1), weights[3])
        x = (x.float() + y.float()).to(x.dtype)
        if self.mlp is not None:
            return (x.float() + self.mlp(self.mid(x.float()).bfloat16()).float()).to(x.dtype)
        h = F.gelu(F.linear(self.mid(x.float()).bfloat16(), self.fc.weight.bfloat16()))
        return (x.float() + F.linear(h, self.down.weight.bfloat16()).float()).to(x.dtype)


class ViT(nn.Module):
    def __init__(self, mlp_config=None):
        super().__init__()
        self.patch = nn.Linear(3 * PATCH**2, W, bias=False)
        self.blocks = nn.ModuleList(Block(mlp_config) for _ in range(DEPTH))
        self.norm = feature_norm(mlp_config is not None)
        self.head = nn.Linear(W, 10)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=.02, a=-.04, b=.04)
            if isinstance(layer, rtx.MXFP8MLP):
                for p in (layer.gate_up_weight, layer.down_weight):
                    nn.init.trunc_normal_(p, std=.02, a=-.04, b=.04)
        if mlp_config is None:
            for layer in self.blocks:
                for p in (layer.attn.out_proj.weight, layer.down.weight):
                    nn.init.normal_(p, std=.02 / math.sqrt(2 * DEPTH))
        else:
            nn.init.zeros_(self.head.bias)
            with torch.no_grad():
                for layer in self.blocks:
                    for p in (layer.attn.out_proj.weight, layer.mlp.down_weight):
                        p.mul_(1 / math.sqrt(2 * DEPTH))

    def forward(self, batch, backend, *, bf16_stream=False):
        pixels, cu, sin, cos, pool, _ = batch
        x = F.linear(pixels, self.patch.weight.bfloat16())
        if not bf16_stream:
            x = x.float()
        for block in self.blocks:
            x = block(x, cu, sin, cos, backend)
        return self.head(self.norm(pool @ x.float()))


def capture(fn):
    for _ in range(3):
        expected = fn()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    stream.synchronize()
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        value = fn()
    finally:
        graph.capture_end()
    graph.replay()
    torch.testing.assert_close(value, expected, atol=1.e-5, rtol=1.e-5)
    return graph, value


def stage(inputs, images, desc):
    ids, slot, aug, _ = desc
    for dst, src in zip(inputs, images.batch(ids, slot, aug), strict=True):
        dst.copy_(src)


def optimizer(model, lr):
    groups = [dict(params=[p for p in model.parameters() if (p.ndim == 2) == decay],
                   weight_decay=.05 if decay else 0.) for decay in (True, False)]
    return torch.optim.AdamW(groups, lr=lr, betas=(.9, .95), fused=True)


def loss_fn(logits, labels):
    return F.cross_entropy(logits, labels, label_smoothing=.1)


@torch.no_grad()
def evaluate(inputs, images, evaluation):
    graph, logits = evaluation
    out, targets = [], []
    for row in images.epoch(192, training=False):
        stage(inputs, images, row)
        graph.replay()
        out.append(logits[:row[-1]].clone())
        targets.append(inputs[-1][:row[-1]].clone())
    out, targets = torch.cat(out), torch.cat(targets)
    loss = F.cross_entropy(out, targets).item()
    if not math.isfinite(loss):
        raise ArithmeticError("nonfinite validation")
    return dict(targets=len(targets), nll=loss, accuracy=float((out.argmax(-1) == targets).float().mean()))


def train(args, images, fa4, seed):
    torch.manual_seed(seed)
    m = ViT()
    init = hashlib.sha256()
    for p in m.parameters():
        init.update(p.detach().numpy().tobytes())
    m.cuda()
    opt = optimizer(m, args.lr)
    backend = fa4 if args.arm == "bf16" else None
    root = args.output / f"{args.arm}-{seed}"
    root.mkdir(parents=True, exist_ok=False)
    inputs = tuple(t.clone() for t in images.batch(*next(images.epoch(seed))[:3]))
    def backward():
        m.zero_grad(set_to_none=True)
        loss = loss_fn(m(inputs, backend), inputs[-1])
        loss.backward()
        return loss.detach()
    n = len(images.index["train"]) // B
    steps = args.epochs * n
    digest = hashlib.sha256()
    meta = dict(task="imagenette", seed=seed, corpus_sha256=images.index["pixels"], steps=steps,
                lr=args.lr, depth=DEPTH, batch=B, tokens=T, patch=PATCH, source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    torch.cuda.synchronize()
    # Both graphs keep their inputs and workspaces for the entire run.
    # Never recapture or retire a graph at an epoch transition.
    with torch.no_grad():
        evaluation = capture(lambda: m(inputs, backend))
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    graph, loss = capture(backward)
    # Check the captured loss with changed input data before optimization.
    stage(inputs, images, next(images.epoch(seed + 1)))
    graph.replay()
    expected = m(inputs, backend)
    torch.testing.assert_close(loss, loss_fn(expected, inputs[-1]), atol=1.e-5, rtol=1.e-5)
    del expected
    state = dict(arm=args.arm, initial=init.hexdigest(), meta=meta, parameters=sum(p.numel() for p in m.parameters()),
                 torch=str(torch.__version__), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), curve=[])
    print("ready", args.arm, seed, state["parameters"], float(loss), flush=True)
    for epoch in range(1, args.epochs+1):
        metrics = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i, row in enumerate(images.epoch(seed * 10000 + epoch)):
            step = (epoch-1)*n + i + 1
            ids, slot, aug, _ = row
            digest.update(ids.tobytes() + bytes([slot]) + aug.tobytes())
            stage(inputs, images, row)
            warm = max(1, steps//10)
            lr = args.lr * min(step/warm, 1.) * (.55+.45*math.cos(math.pi*max(0., (step-warm)/(steps-warm))))
            for group in opt.param_groups:
                group["lr"] = lr
            graph.replay()
            if i == 0:
                torch.cuda.current_stream().synchronize()
            norm = nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
            metrics.append(torch.stack((loss, norm)))
        metrics = torch.stack(metrics).cpu()
        elapsed = time.perf_counter() - start
        if not torch.isfinite(metrics).all():
            raise ArithmeticError("nonfinite loss or gradient")
        peak = torch.cuda.max_memory_allocated() - base
        native = evaluate(inputs, images, evaluation)
        result = dict(step=step, digest=digest.hexdigest(), seconds=elapsed, peak_bytes=peak,
                      train_loss=float(metrics[:, 0].mean()), grad_median=float(metrics[:, 1].median()),
                      grad_p99=float(metrics[:, 1].quantile(.99)), native=native)
        state["curve"].append(result)
        print(args.arm, seed, epoch, json.dumps(result), flush=True)
        (root / "progress.json").write_text(json.dumps(state, indent=2, allow_nan=False))
        torch.cuda.reset_peak_memory_stats()
    state.update(native=native, stream=digest.hexdigest())
    with torch.no_grad():
        state["common"] = native if backend is not None else evaluate(inputs, images, capture(lambda: m(inputs, fa4)))
    tensors = list(m.parameters()) + [t for st in opt.state.values() for t in st.values() if t.is_cuda]
    if not torch.stack([t.isfinite().all() for t in tensors]).all():
        raise ArithmeticError("nonfinite model or AdamW state")
    torch.save(dict(model=m.state_dict(), optimizer=opt.state_dict(), meta=meta), root / "final.pt")
    (root / "result.json").write_text(json.dumps(state, indent=2, allow_nan=False))
    print("done", args.arm, seed, state["common"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fa4-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("bf16", "mxfp8"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[913, 914])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.00035)
    opts = parser.parse_args()
    if opts.epochs < 1:
        parser.error("epochs must be positive")
    with torch.cuda.stream(torch.cuda.Stream()):
        fa, _ = backend_api("fa4", opts)
        data = Images(opts.data)
        for trial in opts.seeds:
            train(opts, data, fa, trial)
