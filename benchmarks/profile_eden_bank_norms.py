"""Pre-clip gradient attribution on independent untimed E36 training replicates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_dense_situ as dense
from . import train_eden_projection as train
from .eden_banks import file, identity, settings
from .eden_banks_cross import OPTIMIZERS, SOURCE, STEPS, make_ids
from .report_eden_banks import audit

SEED = 711


def pieces(name, x):
    if name == "embed_tokens.weight":
        return [("tied", x)]
    if name == "final_norm.weight":
        return [("norm", x)]
    layer, index, param = name.split(".", 2)
    if layer != "layers" or not 0 <= int(index) < 6:
        raise ValueError(name)
    if param == "self_attn.qkv_proj.weight":
        return list(zip(("q", "k", "v"), x.chunk(3), strict=True))
    if param == "self_attn.out_proj.weight":
        return [("o", x)]
    if param == "mlp.gate_up":
        return list(zip(("expert_gate", "expert_up"), x.chunk(2, dim=1), strict=True))
    if param == "mlp.shared_gate_up":
        return list(zip(("shared_gate", "shared_up"), x.chunk(2), strict=True))
    if param == "mlp.down":
        return [("expert_down", x)]
    if param == "mlp.shared_down":
        return [("shared_down", x)]
    if param.startswith("mlp.router."):
        return [("router", x)]
    if "norm" in param:
        return [("norm", x)]
    raise ValueError(name)


def partition(names, tensors):
    keys = []
    views = []
    for n, t in zip(names, tensors, strict=True):
        layer = int(n.split(".")[1]) if n.startswith("layers.") else -1
        for group, v in pieces(n, t):
            views.append(v)
            keys.append((layer, group))
    if sum(v.numel() for v in views) != sum(t.numel() for t in tensors):
        raise ValueError("Incomplete logical partition")
    return keys, views


class Recorder:
    def __init__(self):
        self.names = []
        self.rows = []
        self.keys = None
        self.build = train.make_training_step
        self.clip = dense._clip_masters

    def attach(self, *args, **kw):
        result = self.build(*args, **kw)
        self.names = [k for k, _ in result[1].named_parameters()]
        return result

    @torch.no_grad()
    def measure(self, masters, threshold):
        if threshold != 1.0:
            raise ValueError("Unexpected clipping limit")
        gradients = [p.grad for p in masters]
        keys, views = partition(self.names, gradients)
        if self.keys is None:
            self.keys = keys
        if self.keys != keys or any(t.dtype != torch.float32 for t in views):
            raise ValueError("Changed gradient partition")
        pre = torch.stack(torch._foreach_norm(views))
        total = self.clip(masters, threshold)
        post = torch.nn.utils.get_total_norm(gradients, foreach=True)
        self.rows.append(torch.cat((total.view(1), post.view(1), pre)))
        return total

    def export(self, folder, record):
        if len(self.rows) != STEPS:
            raise ValueError("Missing optimizer steps")
        values = torch.stack(self.rows).cpu().double()
        total, post = values[:, 0], values[:, 1]
        energy = values[:, 2:].square()
        if not torch.isfinite(values).all() or (total <= 0).any():
            raise ValueError("Invalid gradients")
        torch.testing.assert_close(energy.sum(1).sqrt(), total, rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(
            post, total * (1 / (total + 1e-6)).clamp_max(1), rtol=2e-5, atol=1e-7
        )
        for i, row in enumerate(record["records"][1:]):
            sample = total[100 * i : 100 * i + 100]
            if (
                int((sample > 1).sum()) != row["clipped"]
                or abs(float(sample.mean()) - row["grad_norm_mean"]) > 1e-5
            ):
                raise ValueError("Trainer and probe disagree")
        for name, axis in (("group", 1), ("depth", 0)):
            labels = sorted({k[axis] for k in self.keys})
            partitions = torch.stack(
                [
                    energy[:, [key[axis] == label for key in self.keys]].sum(1)
                    for label in labels
                ],
                dim=1,
            )
            torch.testing.assert_close(partitions.sum(1), energy.sum(1))
            with (folder / (name + ".csv")).open("w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["step", "pre", "post", *labels])
                for i, (a, b, items) in enumerate(
                    zip(
                        total.tolist(), post.tolist(), partitions.tolist(), strict=True
                    ),
                    1,
                ):
                    writer.writerow([i, a, b, *items])


def run(base, root, opt, tokens):
    if identity() != SOURCE:
        raise ValueError("Use the archived E36 recipe")
    controls = audit(base, STEPS, SOURCE)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    ids = make_ids(settings(root, opt, "mx", STEPS), tokens, False)
    for policy in ("mx", "constant"):
        args = settings(root, opt, policy, STEPS)
        args.output.mkdir(parents=True, exist_ok=False)
        ref = controls[opt, policy, SEED]
        rec = Recorder()
        torch.compiler.reset()
        with (
            patch.object(train, "make_training_step", rec.attach),
            patch.object(dense, "_clip_masters", rec.measure),
        ):
            train.run(args, SEED, ids)
        dest = file(root, opt, policy, SEED)
        row = json.loads(dest.read_text())
        if (
            any(row[k] != ref[k] for k in row if k != "records")
            or row["records"][0] != ref["records"][0]
        ):
            raise ValueError("Different initial data, weights or optimizer")
        rec.export(args.output, row)
        # Deliberately exclude these trajectories from throughput estimates.
        for point in row["records"]:
            point.pop("tokens_per_second", None)
            point.pop("peak_allocated", None)
        row.update(
            probe=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            source=SOURCE,
            untimed=True,
            bank_policy=policy,
        )
        dest.write_text(json.dumps(row, allow_nan=False, indent=1) + "\n")
        print("VERIFIED", opt, policy, len(rec.rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument("--tokens", type=Path, required=True)
    a = p.parse_args()
    run(a.base, a.root, a.opt, a.tokens)
