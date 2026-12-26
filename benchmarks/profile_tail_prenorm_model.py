"""Run the full decoder with QKV prenorm and no saved normalized BF16 matrix."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import profile_tail_fullgraph as full
from . import tail_prenorm as pre
from . import tail_prenorm_dw as dw

perf = full.perf


class Block(perf.layers.CommonBlock):
    def forward(self, x):
        block = self.block
        attn = block.self_attn
        norm = block.input_layernorm
        qkv = attn.qkv_proj
        if norm.eps != 1e-6:
            raise ValueError("Unexpected epsilon")
        projected = dw.project(x, norm.weight, qkv.weight, qkv.spec)
        c, s = attn.rope.values(projected.shape[1])
        qk = attn.qk_norm
        y = self.core(projected, qk.q_weight, qk.k_weight, c, s, qk.eps)
        x = x + block.post_attention_layernorm(attn.out_proj(y))
        norm = block.pre_feedforward_layernorm
        return x + block.post_feedforward_layernorm(
            block.mlp(self.norm(x, norm.weight, norm.eps))
        )


def run(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    control = reference.parent / "compiled" / reference.name
    old = json.loads(control.read_text())
    if old["control"] != sha256(reference.read_bytes()).hexdigest():
        raise ValueError("Different reference")
    with TemporaryDirectory() as temp, patch.object(perf.layers, "CommonBlock", Block):
        out = Path(temp) / "result.json"
        full.run(reference, out)
        result = json.loads(out.read_text())
    for mode, r in result["models"].items():
        if any(r[key] != old["models"][mode][key] for key in ("init", "rng", "plans")):
            raise ValueError("Changed initial state, random stream or schedules")
    result["setup"].update(dest=str(dest), qkv="recompute_in_dw_pack")
    result["compiled_reference"] = sha256(control.read_bytes()).hexdigest()
    result["prenorm_source"] = sha256(
        Path(__file__).read_bytes()
        + Path(pre.__file__).read_bytes()
        + Path(dw.__file__).read_bytes()
    ).hexdigest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
