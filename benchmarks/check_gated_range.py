"""Apply both gating functions to identical pretrained inputs. This is a range probe only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks._activation_storage import gated, pack, unpack
from benchmarks.train_byte_attention import ByteLM, examples, linear
from benchmarks.train_decoder import _sha256


@torch.no_grad()
def probe(args):
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    cfg = state["config"]
    meta = json.loads(args.steps.read_text())["meta"]
    if (meta["checkpoint_sha256"] != _sha256(args.checkpoint)
            or meta["corpus_sha256"] != _sha256(args.corpus)):
        raise ValueError("probe data mismatch")
    data = np.load(args.corpus, mmap_mode="r")
    model = ByteLM(cfg["task"], False, cfg["layers"], cfg["bound"], cfg["head_dim"])
    model.load_state_dict(state["model"])
    model.eval().cuda()
    measurements = {"silu": [], "situ": []}

    def measure(layer):
        def hook(module, inputs, y):
            gate, up = linear(layer.up, y).chunk(2, -1)
            for name, rows in measurements.items():
                x = gated(gate, up, name)
                decoded = unpack(*pack(x)).float()
                rows.append(torch.stack((x.abs().amax(), x.norm(), (decoded-x).norm(),
                                         (decoded == 0).logical_and(x != 0).sum(), x.new_tensor(x.numel()))))
        return hook

    for layer in model.blocks:
        layer.mid.register_forward_hook(measure(layer))
    for i, start in enumerate(meta["offsets"][:args.windows]):
        ids, _, pos, cu = examples(data[start:start+cfg["tokens"]], cfg["bound"],
                                   mlm=cfg["task"] == "bidi", seed=meta["seed"]+i+1, rate=.15)
        model(ids.cuda(), pos.cuda(), cu.cuda())
    result = {"task": cfg["task"], "windows": args.windows, "script_sha256": _sha256(Path(__file__))}
    for name, rows in measurements.items():
        maximum, norm, err, lost, n = torch.stack(rows).double().T
        result[name] = dict(max_abs=maximum.max().item(), median_layer_peak=maximum.median().item(),
                            rms=(norm.norm()/n.sum().sqrt()).item(), relative=(err.norm()/norm.norm()).item(),
                            lost=int(lost.sum()), count=int(n.sum()))
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "corpus", "steps", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--windows", type=int, default=4)
    probe(p.parse_args())
