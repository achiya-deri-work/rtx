"""Short matched continuations from the saved MXFP8-O encoder checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import rtx
from benchmarks.bench_output_backward import attention, tune
from benchmarks.train_attention_convergence import (
    BOUND, HEAD_DIM, HOLDOUT, MASK, MLP, TOKENS, VAL, WIDTH, Encoder, batches, capture,
    digest_batch, evaluate, examples, split_windows,
)
from benchmarks.train_decoder import _sha256


class StudyEncoder(Encoder):
    def forward(self, ids, pos, cu):
        x = self.embed(ids)
        sin, cos = self.sin[pos], self.cos[pos]
        for block in self.blocks:
            x = x + attention(block.pre(x).bfloat16(), block.attn, sin, cos, cu, BOUND, self.arm, self.path)
            x = x + rtx.mxfp8_mlp(block.mid(x).bfloat16(), block.up.weight.bfloat16(),
                                   block.down.weight.bfloat16(), activation="gelu", config=MLP)
        return F.linear(self.norm(x).bfloat16(), self.embed.weight[:MASK].bfloat16()).float()


def distance(a, b):
    def norm(xs):
        return torch.stack([x.float().norm() for x in xs]).norm()
    def rel(pairs):
        return float(norm([y-x for x,y in pairs]) / norm([x for x,y in pairs]).clamp_min(1.e-20))
    sets = dict(all="", proj="attn.out_proj", gain="attn.log_gain", query="attn.q_proj",
                key="attn.k_proj", value="attn.v_proj")
    return {k: rel([(v, b[n]) for n, v in a.items() if target in n]) for k, target in sets.items()}



def probe(args, model_state, optimizer_state, data, train, n, seed, path):
    """Replay independent batches with identical weights and AdamW history."""
    model = StudyEncoder("restore").cuda()
    model.path = path
    model.load_state_dict(model_state)
    params = list(model.parameters())
    opt = torch.optim.AdamW([dict(params=[p for p in params if (p.ndim == 2) == decay])
                            for decay in (True, False)], fused=True)
    opt.load_state_dict(optimizer_state)
    for group in opt.param_groups:
        group["lr"] = args.lr
    state = params + [v for p in params for v in opt.state[p].values()]
    origin = [x.detach().clone() for x in state]

    def replay(batch, mode):
        ids, labels, pos, cu = batch
        model.arm = mode
        with torch.no_grad():
            torch._foreach_copy_(state, origin)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(ids, pos, cu), labels)
        loss.backward()
        gradients = {k: x.grad.clone() for k, x in model.named_parameters()}
        torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
        opt.step()
        updates = {k: x.detach() - base for (k, x), base in zip(model.named_parameters(), origin)}
        return dict(grad=gradients, update=updates)

    rows = []
    for i, start in enumerate(train[n:n+args.probe]):
        batch = tuple(x.cuda() for x in examples(data[start:start+TOKENS], BOUND, mlm=True,
                                                seed=seed+n+i+1, rate=.15))
        base = replay(batch, "restore")
        row = {}
        for mode in ("restore", *args.candidates):
            trial = replay(batch, mode)
            row[mode] = {k: distance(base[k], trial[k]) for k in base}
            del trial
        rows.append(row)
        print(i, {k: round(v["update"]["all"], 6) for k,v in row.items()}, flush=True)
    (args.output / "probe.json").write_text(json.dumps(rows, allow_nan=False))


def run(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    meta = checkpoint["config"]
    if (meta["arm"] != "output" or checkpoint["step"] != meta["steps"]
            or meta["corpus_sha256"] != _sha256(args.corpus)):
        raise ValueError("use the original corpus and completed MXFP8 O checkpoint")
    path = tune(args.output, TOKENS, 8 * HEAD_DIM, WIDTH)
    data = np.load(args.corpus, mmap_mode="r")
    n = meta["steps"]
    train, tail = split_windows(data, TOKENS, n + max(args.steps, args.probe), VAL + HOLDOUT + 2, meta["seed"])
    assert tail.start == meta["holdout_start"]
    if args.probe:
        return probe(args, checkpoint["model"], checkpoint["optimizer"], data, train, n, meta["seed"], path)
    held = [tuple(x.cuda() for x in batch) for batch in batches(data, tail[:128], 94627)]
    report = dict(meta=meta, lr=args.lr, steps=args.steps, rate=.15, checkpoint_stream=checkpoint["stream"],
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), arms={})
    initial = {k: x.cuda() for k, x in checkpoint["model"].items()}

    def arm(mode, ref):
        model = StudyEncoder(mode)
        model.path = path
        model.load_state_dict(checkpoint["model"])
        model.cuda()
        params = list(model.parameters())
        groups = [dict(params=[p for p in params if (p.ndim == 2) == decay]) for decay in (True, False)]
        opt = torch.optim.AdamW(groups, fused=True)
        opt.load_state_dict(checkpoint["optimizer"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        def batch(i):
            start = train[n + i]
            return examples(data[start:start+TOKENS], BOUND, mlm=True, seed=meta["seed"]+n+i+1, rate=.15)
        inputs = tuple(x.cuda() for x in batch(0))
        graph, loss = capture(model, inputs)
        stream = hashlib.sha256()
        rec = dict(history=[], pre=evaluate(model, held))
        print(mode, "start", rec["pre"]["bits"], flush=True)
        result = {}
        for i in range(args.steps):
            values = batch(i)
            digest_batch(stream, values)
            for dst, src in zip(inputs, values, strict=True):
                dst.copy_(src, non_blocking=True)
            graph.replay()
            if i == 0:
                result["grad"] = {k: x.grad.clone() for k, x in model.named_parameters()}
            grad = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
            opt.step()
            if i == 0:
                result["update"] = {k: x.detach() - initial[k] for k, x in model.named_parameters()}
                if ref is not None:
                    rec["first"] = {k: distance(ref[k], result[k]) for k in result}
                    print(mode, rec["first"], flush=True)
                    result.clear()
            nll, magnitude = torch.stack([loss, grad]).tolist()
            if not math.isfinite(nll + magnitude):
                raise FloatingPointError((mode, i, nll, magnitude))
            rec["history"].append([nll, magnitude])
        rec["stream"] = stream.hexdigest()
        rec["native"] = evaluate(model, held)
        model.arm = "restore"
        rec["common"] = evaluate(model, held)
        finites = [torch.isfinite(x).all() for p in params for x in
                   (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])]
        assert torch.stack(finites).all().item()
        print(mode, "final", rec["native"]["bits"], rec["common"]["bits"], flush=True)
        report["arms"][mode] = rec
        assert len({row["stream"] for row in report["arms"].values()}) == 1
        (args.output / "learning.json").write_text(json.dumps(report, allow_nan=False))
        return result

    ref = arm("restore", None)
    for mode in args.candidates:
        arm(mode, ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3.e-5)
    parser.add_argument("--probe", type=int, default=0, help="Run this many independent one-step comparisons")
    parser.add_argument("--candidates", nargs="+", choices=("rescale", "square_restore", "square", "fused"))
    args = parser.parse_args()
    if not args.candidates:
        args.candidates = ["rescale", "square_restore", "square"] if args.probe else ["rescale", "square"]
    args.output.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
