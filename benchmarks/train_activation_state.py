"""Paired BF16 versus MXFP8 activation storage on packed FineWeb byte encoders."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks._activation_storage import set_storage
from benchmarks.check_activation_state import compare, group, optimizer_for, qk_hooks, snapshot
from benchmarks.train_byte_attention import ByteLM, capture, evaluate, examples, split_windows, step_policy
from benchmarks.train_decoder import _sha256


def matched(model, opt, batches, activation):
    """Change only the GLU hidden boundary. Reset all weights and AdamW buffers for every step."""
    params = list(model.parameters())
    names = [group(name) for name, _ in model.named_parameters()]
    buffers = params + [opt.state[p][key] for p in params for key in ("exp_avg", "exp_avg_sq", "step")]
    saved = [v.detach().clone() for v in buffers]
    rows = []
    for ids, labels, pos, cu in batches:
        row = {}
        for mode in ("bf16", "saved", "both"):
            with torch.no_grad():
                torch._foreach_copy_(buffers, saved)
            set_storage(model, activation, mode)
            opt.zero_grad(set_to_none=True)
            logits = model(ids, pos, cu)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
            opt.step()
            values = snapshot(model, saved[:len(params)])
            info = dict(bits=loss.item()/math.log(2), raw_norm=norm.item())
            if mode == "bf16":
                ref = values
                ref_logits = logits.detach()
            else:
                if mode == "saved" and not torch.equal(logits.detach(), ref_logits):
                    raise RuntimeError("Stored-state precision altered forward")
                info.update(compare(names, ref, values))
            row[mode] = info
        rows.append(row)
    return rows


def run(args, activation, storage, mode, data, offsets, validation):
    torch.manual_seed(args.seed)
    model = ByteLM("bidi", False, args.layers, args.bound, 64)
    initial = hashlib.sha256()
    for p in model.parameters():
        initial.update(p.detach().numpy().tobytes())
    model.cuda()
    set_storage(model, activation, storage)
    params = list(model.parameters())
    opt = optimizer_for(params, args.lr)
    select = qk_hooks(model) if mode != "bf16" else None

    def batch(i, offset, rate):
        return examples(data[offset:offset+args.tokens], args.bound, mlm=True, seed=args.seed+i, rate=rate)

    buffers = tuple(x.cuda() for x in batch(1, offsets[0], .30))
    if select:
        select(mode, buffers[-1])
    graph, loss = capture(model, buffers)
    digest = hashlib.sha256()
    history = []
    for i, offset in enumerate(offsets, 1):
        lr, rate = step_policy(i, args.steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        for dst, source in zip(buffers, batch(i, offset, rate), strict=True):
            digest.update(source.numpy().tobytes())
            dst.copy_(source, non_blocking=True)
        graph.replay()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
        opt.step()
        bits, grad = torch.stack((loss / math.log(2), norm)).tolist()
        if not math.isfinite(bits + grad):
            raise FloatingPointError((activation, storage, mode, i))
        history.append((bits, grad))
        if i % 128 == 0:
            print(activation, storage, mode, i, np.mean(history[-64:], 0), flush=True)
    del graph, loss
    for tensor in params + [opt.state[p][k] for p in params for k in ("exp_avg", "exp_avg_sq")]:
        if not torch.isfinite(tensor).all():
            raise FloatingPointError("non-finite parameter or AdamW moment")
    if select:
        # Each validation batch has its own offset tensor, unlike graph replay.
        scores = []
        for b in validation:
            select(mode, b[-1])
            scores.extend(evaluate(model, [b])["batches"])
        nll, targets, hits = map(sum, zip(*scores))
        native = dict(bits=nll / targets / math.log(2), targets=int(targets), accuracy=hits / targets,
                      batches=scores)
        select("bf16", None)
    else:
        native = evaluate(model, validation)
    set_storage(model, activation, "bf16")
    common = evaluate(model, validation)
    print("score", activation, storage, mode, native["bits"], common["bits"], flush=True)
    probes = []
    if storage == mode == "bf16" and activation != "gelu":
        probes = matched(model, opt, validation[:16], activation)
    return dict(activation=activation, storage=storage, mode=mode, initial=initial.hexdigest(),
                parameters=sum(p.numel() for p in params), stream=digest.hexdigest(),
                history=history, native=native, common=common, probes=probes)


def main(args):
    torch.use_deterministic_algorithms(True)
    data = np.load(args.corpus, mmap_mode="r")
    offsets, val = split_windows(data, args.tokens, args.steps, args.val_batches, args.seed)
    validation = [tuple(x.cuda() for x in examples(data[o:o+args.tokens], args.bound, mlm=True,
                                                   seed=71825+i, evaluation=True))
                  for i, o in enumerate(val)]
    results = dict(seed=args.seed, tokens=args.tokens, steps=args.steps, lr=args.lr, layers=args.layers,
                   bound=args.bound, val_start=val.start, torch=str(torch.__version__),
                   device=torch.cuda.get_device_name(), corpus_sha256=_sha256(args.corpus),
                   source={n: _sha256(Path(__file__).with_name(n + ".py"))
                           for n in ("train_activation_state", "check_activation_state", "_activation_storage")},
                   trials=[])
    cases = [(a, s, "bf16") for a in ("silu", "situ") for s in ("bf16", "both", "saved")]
    cases += [("gelu", "bf16", m) for m in ("bf16", "square", "square_dense_vjp")]
    for case in cases:
        item = run(args, *case, data, offsets, validation)
        for key in ("initial", "stream"):
            if results["trials"] and item[key] != results["trials"][0][key]:
                raise RuntimeError(f"Unmatched {key}")
        results["trials"].append(item)
        args.output.write_text(json.dumps(results, allow_nan=False) + "\n")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--bound", type=int, default=1024)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--layers", type=int, default=18)
    p.add_argument("--lr", type=float, default=.0004)
    p.add_argument("--val-batches", type=int, default=64)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(p.parse_args())
