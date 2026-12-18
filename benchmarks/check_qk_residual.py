"""Replay trained Q/K activations and fixed attention cotangents against FP32 autograd."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
import torch.nn.functional as F

import rtx
from benchmarks.train_saved_glu import ByteLM, capture, configure, examples, split_windows, _sha256


def time_graphs(model, batch):
    graphs, memory, losses = {}, {}, {}
    for arm in ("qk", "qk_input", "qk_residual"):
        configure(model, arm, "silu")
        # Eager live allocations after forward, relative to the same loaded model.
        model.zero_grad(set_to_none=True)
        ids, labels, pos, cu = batch
        for _ in range(2):
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            loss = F.cross_entropy(model(ids, pos, cu), labels)
            live = torch.cuda.memory_allocated() - before
            loss.backward()
            peak = torch.cuda.max_memory_allocated() - before
            model.zero_grad(set_to_none=True)
            del loss
        memory[arm] = dict(live=live, peak=peak)
        graphs[arm], losses[arm] = capture(model, batch)
    if len({v.item() for v in losses.values()}) != 1:
        raise RuntimeError("fixed-weight losses differ")
    result = {}
    for other in ("qk", "qk_input"):
        groups = []
        for i, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
            if i:
                time.sleep(4)
            times = {"A": [], "B": []}
            for key in order:
                graph = graphs[other if key == "A" else "qk_residual"]
                graph.replay()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(5):
                    graph.replay()
                end.record()
                end.synchronize()
                times[key].append(start.elapsed_time(end)/5)
            groups.append(times)
        a, b = (median(t for group in groups for t in group[k]) for k in ("A", "B"))
        result[other] = dict(baseline_ms=a, residual_ms=b, ratio=b/a, groups=groups)
    return dict(memory_bytes=memory, timing=result)


def reference(q, k, w, log, s, c, eps):
    def rotate(x, a):
        v = F.rms_norm(x.float(), (x.size(-1),), eps=eps) * a
        i, j = v.chunk(2, -1)
        return torch.cat((i*c[:, None] - j*s[:, None], j*c[:, None] + i*s[:, None]), -1)
    return rotate(q, w[0]) * log.view(1, -1, 1).exp(), rotate(k, w[1])


def measure(layer, args, upstream, eps, stress=None):
    q, k, sin, cos = args
    w = layer.rmsnorm_weight.detach().clone()
    if stress == "unit":
        w.fill_(1)
    if stress == "uneven":
        w[..., :32] /= 16
    a, b = w.abs().chunk(2, -1)
    ratio = torch.maximum(a / b, b / a)
    leaves = [t.detach().requires_grad_() for t in (q, k, w, layer.scales)]
    inputs = (*leaves, sin, cos)
    ref = reference(*inputs, eps)
    grads = torch.autograd.grad(ref, leaves, upstream)
    out = {}
    baseline = None
    for state in ("output", "input", "residual"):
        packed = rtx.qknorm_rope_scale(*inputs, eps=eps, output_format="mxfp8",
                                      backward_state=state, tuning_policy=False)
        buffers = [t for v in packed for t in (v.payload.view(torch.uint8), v.scales)]
        if baseline is None:
            baseline = buffers
        elif not all(torch.equal(x, y) for x, y in zip(baseline, buffers)):
            raise RuntimeError("saved state changed forward bytes")
        y = tuple(t.dequantize() for t in packed)
        got = torch.autograd.grad(y, leaves, upstream)
        errors = {}
        for label, g, r in zip(("q", "k", "affine", "log_gain"), got, grads):
            # Input gradients use the BF16 public boundary in both implementations.
            diff = g.float() - r.float()
            stats = torch.stack((diff.square().sum(), r.float().square().sum(), diff.abs().max()))
            errors[label] = stats.tolist()
        out[state] = errors
    return dict(eps=eps, stress=stress, max_ratio=ratio.max().item(), metrics=out)


def summarize(rows):
    summary = {}
    for state in ("output", "input", "residual"):
        summary[state] = {}
        for name in ("q", "k", "affine", "log_gain"):
            e, r, a = np.array([v["metrics"][state][name] for v in rows]).T
            summary[state][name] = dict(relative_l2=float(np.sqrt(e.sum()/r.sum())), max_abs=float(a.max()))
    return dict(max_ratio=max(v["max_ratio"] for v in rows), errors=summary)


def main(args):
    torch.use_deterministic_algorithms(True)
    model = ByteLM("bidi", False, 18, 1024, 64)
    model.load_state_dict(torch.load(args.weights, weights_only=True, map_location="cpu"))
    configure(model, "qk_residual", "silu")
    model.cuda()
    data = np.load(args.corpus, mmap_mode="r")
    _, validation = split_windows(data, 4096, 2048, 256, 843)
    if args.timing:
        start = validation[0]
        batch = tuple(t.cuda() for t in examples(data[start:start+4096], 1024, mlm=True,
                                                seed=71825, evaluation=True))
        result = time_graphs(model, batch)
        args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
        return
    samples = []

    def record(layer, inputs, outputs):
        dy = []
        for i, t in enumerate(outputs):
            dy.append(None)
            t.register_hook(lambda grad, j=i: dy.__setitem__(j, grad.detach()))
        samples.append((layer, tuple(x.detach() for x in inputs), dy))

    for block in model.blocks:
        block.qk.register_forward_hook(record)
    cases = {"trained": (1e-5, None), "small_eps": (1e-8, None), "large_eps": (1e-3, None),
             "unit": (1e-5, "unit"), "uneven": (1e-5, "uneven")}
    rows = {k: [] for k in cases}
    for i, start in enumerate(validation[:args.windows]):
        samples.clear()
        ids, labels, pos, cu = (t.cuda() for t in examples(data[start:start+4096], 1024, mlm=True,
                                                           seed=71825+i, evaluation=True))
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(ids, pos, cu), labels).backward()
        if len(samples) != 18:
            raise RuntimeError("missing prologue taps")
        for j, (layer, inputs, dy) in enumerate(samples):
            for case, (eps, stress) in cases.items():
                rows[case].append(dict(window=i, layer=j, **measure(layer, inputs, dy, eps, stress)))
        print("window", i, flush=True)
    result = dict(summary={k: summarize(rs) for k, rs in rows.items()}, rows=rows,
                  checkpoint=_sha256(args.weights), corpus=_sha256(args.corpus),
                  torch=str(torch.__version__), device=torch.cuda.get_device_name())
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(parser.parse_args())
