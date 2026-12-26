"""Measure the fused D512 adjoint on top of the ordered embedding comparison."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import d512_rotary as op
from . import train_d512_ordered as prior

model = prior.train.frozen.study
perf = prior.perf
digest = prior.digest


def fused(self, x):
    b = self.block
    attn = b.self_attn
    proj = attn.qkv_proj
    c, s = attn.rope.values(x.shape[1])
    qk = attn.qk_norm
    if qk.eps != 1e-6 or x.shape[1:] != (512, 512):
        raise ValueError("Expected D512 with QK normalization")
    q, k, v = op.QKV.apply(
        x.view(-1, 512),
        b.input_layernorm.weight,
        proj.weight,
        torch.stack((qk.q_weight, qk.k_weight)),
        c,
        s,
        proj.spec,
    )
    y = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        .transpose(1, 2)
        .reshape_as(x)
    )
    x = x + b.post_attention_layernorm(attn.out_proj(y))
    mlp = b.mlp.source
    z = model.situ.project(
        x,
        b.pre_feedforward_layernorm.weight,
        mlp.gate_up_proj.weight,
        mlp.down_proj.weight,
        self.plan,
    )
    return x + b.post_feedforward_layernorm(z)


@contextmanager
def deploy():
    before = model.Block.forward

    def choose(self, x):
        if self.block.self_attn.qkv_proj.spec == 1:
            return before(self, x)
        return fused(self, x)

    with patch.object(model.Block, "forward", choose):
        yield


def run(name, dest):
    with TemporaryDirectory() as tmp, deploy():
        path = Path(tmp) / name
        prior.run(name, path)
        row = json.loads(path.read_text())
    row["setup"].update(dest=str(dest), rotary_pack=True)
    row.update(
        rotary_source=digest(Path(op.__file__)), rotary_driver=digest(Path(__file__))
    )
    with dest.open("x") as f:
        json.dump(row, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["d512-m8-1", "d512-m16-1", "d512-m32-0"])
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.case + ".json", a.dest)
