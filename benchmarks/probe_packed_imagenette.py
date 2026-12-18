"""Check classification gradients and benchmark matched steps from one trained checkpoint."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.train_packed_imagenette import (
    B, SHAPES, Images, ViT, backend_api, capture, layout, loss_fn, optimizer, stage,
)


def copy_pack_(static, batch):
    """Stage a complete classifier pack without changing pointers between replays."""
    patches, offsets, sin, cos, pool, labels = batch
    slots = len(static[-1])
    if (not 0 < len(labels) <= slots or len(patches) != len(static[0])
            or len(offsets) != len(labels) + 1 or len(pool) != len(labels)):
        raise ValueError("pack does not fit this graph")
    static[0].copy_(patches)
    static[1][:len(offsets)].copy_(offsets)
    static[1][len(offsets):].fill_(len(patches))
    static[2].copy_(sin)
    static[3].copy_(cos)
    static[4][:len(pool)].copy_(pool)
    static[4][len(pool):].zero_()
    static[5][:len(labels)].copy_(labels)
    static[5][len(labels):].fill_(-100)


def slots(images, snapshot):
    """Vary the number of real images, including a return to the first layout."""
    m, _ = load_model(snapshot)
    rng = np.random.default_rng(521)
    packs = []
    for shapes in ([(16, 24), (20, 32)] * 16, SHAPES["mixed"], [(32, 56), (48, 48)] * 4):
        images.bank.append(tuple(v.cuda() for v in layout(shapes)))
        ids = rng.choice([r[0] for r in images.index["val"]], size=len(shapes), replace=False)
        aug = np.tile(np.array([1, 0, 0, 0, 1], dtype=np.float32), (len(shapes), 1))
        packs.append(images.batch(ids, -1, aug))
    static = tuple(t.clone() for t in packs[0])

    def backward(inputs):
        m.zero_grad(set_to_none=True)
        pred = m(inputs, None)
        loss_fn(pred, inputs[-1]).backward()
        return pred.detach()

    graph, pred = capture(lambda: backward(static))
    grads = [p.grad for p in m.parameters()]
    results = []
    try:
        for batch in (*packs, packs[0]):
            copy_pack_(static, batch)
            graph.replay()
            exact = backward(batch)
            count = len(batch[-1])
            diff = compare(exact, pred[:count])
            values = [compare(p.grad, g) for p, g in zip(m.parameters(), grads, strict=True)]
            if diff["relative_l2"] > .01 or max(v["relative_l2"] for v in values) > .1:
                raise ValueError(f"slot replay failed on {count} images")
            results.append(dict(images=count, logits=diff, gradients=values))
    finally:
        torch.cuda.synchronize()
        graph.reset()
    return results


def install_resized(images):
    # V3Det 16-image aspect-ratio replay at patch stride eight.
    shapes = [(24, 40), (24, 40), (24, 32), (24, 40), (24, 32), (24, 40),
              (24, 32), (24, 32), (24, 32), (28, 36), (24, 40), (24, 32),
              (24, 40), (32, 24), (32, 32), (28, 36)]
    images.bank.append(tuple(v.cuda() for v in layout(shapes)))


def load_model(snapshot):
    from rtx.mlp import _parse
    config = _parse(json.dumps(snapshot["mlp_config"])) if "mlp_config" in snapshot else None
    m = ViT(config).cuda()
    m.load_state_dict(snapshot["model"])
    opt = optimizer(m, snapshot["meta"]["lr"])
    opt.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
    return m, opt


def compare(x, y):
    x, y = x.float().flatten(), y.float().flatten()
    scale, norm = x.norm(), y.norm()
    error = (x-y).norm()
    return dict(relative_l2=float(error/scale) if scale else None,
                cosine=float(torch.dot(x, y)/(scale*norm)) if scale and norm else None,
                ref_l2=float(scale), error_l2=float(error))


def grouped(model, values):
    return {key: torch.cat([values[n].flatten() for n, _ in model.named_parameters() if key in n])
            for key in ("log_gain", "qk_weight", "attn.", "head.", "")}


def report(a, b):
    out = {k or "all": compare(v, b[k]) for k, v in a.items()}
    out["gain_by_layer"] = [compare(x, y) for x, y in zip(a["log_gain"].view(-1, 8),
                                                            b["log_gain"].view(-1, 8), strict=True)]
    return out


def diagnose(images, snapshot, fa):
    # No graph is live while loading states or changing gradient ownership.
    model, _ = load_model(snapshot)
    samples = []
    aggregate = [{}, {}]
    stream = images.epoch(98326)
    for i in range(16):
        ids, _, aug, _ = next(stream)
        slot = i % 4
        batch = images.batch(ids, slot, aug)
        rows = []
        for index, backend in enumerate((fa, None)):
            model.zero_grad(set_to_none=True)
            pred = model(batch, backend)
            loss = loss_fn(pred, batch[-1])
            loss.backward()
            g = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
            for name, grad in g.items():
                if i % 8 == 0:
                    aggregate[index][name] = grad / 8
                else:
                    aggregate[index][name].add_(grad / 8)
            rows.append((pred.detach(), float(loss.detach()), grouped(model, g)))
        samples.append(dict(shape=list(SHAPES)[slot], logits=compare(rows[0][0], rows[1][0]),
                            loss=[r[1] for r in rows], gradients=report(rows[0][2], rows[1][2])))
        for size in (16, 128):
            if (size == 16 and i >= 4) or (size == 128 and i % 8 != 7):
                continue
            arms = []
            for index, backend in enumerate((fa, None)):
                m, opt = load_model(snapshot)
                if size == 16:
                    loss_fn(m(batch, backend), batch[-1]).backward()
                else:
                    for name, p in m.named_parameters():
                        p.grad = aggregate[index][name].clone()
                before = {n: p.detach().clone() for n, p in m.named_parameters()}
                norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                clipped = grouped(m, {n: p.grad for n, p in m.named_parameters()})
                opt.step()
                update = grouped(m, {n: p.detach()-before[n] for n, p in m.named_parameters()})
                arms.append((float(norm), clipped, update))
            row = dict(norms=[r[0] for r in arms], clipped=report(arms[0][1], arms[1][1]),
                       updates=report(arms[0][2], arms[1][2]))
            if size == 128:
                row["gradients"] = report(*[grouped(model, g) for g in aggregate])
            samples[-1][f"step_{size}"] = row
    return samples


def build_step(snapshot, inputs, backend):
    model, opt = load_model(snapshot)

    def backward():
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model(inputs, backend), inputs[-1])
        loss.backward()
        return loss.detach()

    graph, result = capture(backward)
    params = list(model.parameters())
    state = params + [opt.state[p][key] for p in params for key in ("exp_avg", "exp_avg_sq", "step")]
    saved = [t.detach().clone() for t in state]

    @torch.no_grad()
    def restore():
        torch._foreach_copy_(state, saved)

    def step():
        graph.replay()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()

    # Keep the graph, result, model, optimizer, inputs and all saved state live.
    return restore, step, result, graph, model


def benchmark(images, snapshot, fa, trace):
    if not trace:
        try:
            from paired_bench import measure
        except ModuleNotFoundError:
            from benchmarks.profile_transformer_stack import paired as measure
    ids, _, aug, _ = next(images.epoch(98326))
    results = {}
    install_resized(images)
    for name, slot in (("mixed", 0), ("outlier", 3), ("resized", -1)):
        desc = (ids, slot, aug, B)
        inputs = tuple(t.clone() for t in images.batch(ids, slot, aug))
        arms = {name: build_step(snapshot, inputs, backend) for name, backend in (("A", fa), ("B", None))}
        def prepare(arm):
            arms[arm][0]()

        def step(arm):
            stage(inputs, images, desc)
            arms[arm][1]()

        controls = {}
        for arm in arms:
            prepare(arm)
            step(arm)
            controls[arm] = float(arms[arm][2])
        if trace:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for arm in arms:
                prepare(arm)
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range(f"{name}/{arm}"):
                    step(arm)
                    torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        else:
            rec = measure(lambda: step("A"), lambda: step("B"), prepare=prepare,
                          metadata=dict(case=name, tokens=len(inputs[0]), bound=4096, losses=controls,
                                        A="FA4", B="RTX MXFP8"))
            results[name] = rec
            print(name, rec["summary"], flush=True)
        torch.cuda.synchronize()
        for arm in arms:
            if not np.isclose(float(arms[arm][2]), controls[arm], atol=1.e-5):
                raise RuntimeError("Training loss changed across restored replays")
            arms[arm][3].reset()
        del arms
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fa4-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("diagnose", "bench", "trace", "slots"), required=True)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        fa4, info = backend_api("fa4", args)
        data = Images(args.data)
        snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.mode == "diagnose":
            result = diagnose(data, snap, fa4)
        elif args.mode == "slots":
            result = slots(data, snap)
        else:
            result = benchmark(data, snap, fa4, args.mode == "trace")
        args.output.write_text(json.dumps(dict(meta=snap["meta"], fa4=info["pin"], result=result),
                                          allow_nan=False, indent=2))
