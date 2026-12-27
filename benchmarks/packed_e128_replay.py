"""Run the E128 training recipe from its checked-in per-role search records."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtx.autotune.eden_projection import DirectSchedule

from . import train_tuned_e128 as stack
from .train_tuned_e128 import job, search, state

ROOT = Path("docs/nvfp4_goal/masked_e128/depth8/tuned")


class Update(job.job.Update):
    """Keep the original dense, clipping and data recipe. Replace the entire expert writer."""

    @torch.no_grad()
    def __init__(self, model, opt, *args, **kwargs):
        from rtx.optim._publication import Group

        super().__init__(model, opt, *args, **kwargs)
        self.publication = Group([(p, m) for p, m, *_ in self.banks], self.muon)
        self.flags = self.publication.flags
        self.writers = self.publication.writers
        self.repaired = []
        for (p, w), (edge, _, first, second, *_) in zip(self.writers, self.banks, strict=True):
            assert p is edge
            w.m, w.v = first, second
            p.set_(p.new_zeros(()).expand_as(p))
        for i, layer in enumerate(model.layers):
            bank = layer.mlp
            assert bank.plan.dx_panel == bank.plan.down_panel == 128
            a, b = self.writers[2 * i][1], self.writers[2 * i + 1][1]
            assert self.writers[2 * i][0] is bank.gate_up and self.writers[2 * i + 1][0] is bank.down
            bank.published_weights = (a.outer, b.outer, *a.layouts, *b.layouts)
            del bank.gu_peak, bank.down_peak
        self.banks.clear()

    @torch.no_grad()
    def __call__(self):
        self.publication.check_gradients()
        self.step.add_(1)
        norms = torch._foreach_norm([p.grad for p in self.params], 2, dtype=torch.float32)
        norm = torch.linalg.vector_norm(torch.stack(norms))
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        for p, m in self.ordinary:
            m.grad = p.grad.float() * clip
        self.adam.step()
        for p, m in self.ordinary:
            p.copy_(m)
        if self.muon:
            job.packed.grouped.dense.grouped(self.dense_plan, clip, self.rates)
            rates = self.rates
        else:
            rates = torch.stack(
                (clip, self.lr * 0.1, self.lr / (1 - 0.9**self.step), (1 - 0.95**self.step).sqrt())
            )
        self.publication.advance(clip, rates)
        return norm


def build(a, key, schedules):
    m = search.build(a, key)
    for layer in m.layers:
        for role, result in schedules.items():
            if role == "out":
                proj = layer.self_attn.out_proj
                proj._training_plans[(proj.weight.device, 32768)] = SimpleNamespace(
                    config=DirectSchedule(**result["plan"])
                )
            else:
                search.apply(layer, role, result["plan"])
    return m


def validate(arm, ref, letter):
    stack.validate(arm, ref, letter)
    if letter == "B":
        for _, w in arm.opt.writers:
            assert w.next.item() == w.master.bfloat16().abs().amax().float().clamp_min(1e-20).item()
            assert w.next.item() <= 1792 * w.outer.item()


def replay(opt, folder, repeats):
    if not 1 <= repeats <= 93:
        raise ValueError("1 to 93 steps per window")
    folder.mkdir(parents=True, exist_ok=True)
    a, ids, _, ref = stack.load(opt, 742)
    schedules = json.loads((ROOT / f"{opt}.search.json").read_text())
    results = {}
    pool = torch.cuda.graph_pool_handle()
    with job.packed.test.setup(opt), patch.object(job.job.Replay, "pool", pool):
        arms = {}
        for letter, key in (("B", "publish"), ("A", "mx")):
            nv = letter == "B"
            with (
                patch.object(job.job, "Update", Update if nv else job.job.Update),
                patch.object(job.job, "Replay", state.CheckedReplay if nv else job.job.Replay),
            ):
                arm = job.job.Arm(
                    a,
                    key,
                    ids,
                    model_factory=lambda args, k, nv=nv: build(args, k, schedules["nv" if nv else "mx"]),
                )
            job.verify_model(arm, nv)
            validate(arm, ref, letter)
            arms[letter] = arm
            results[letter] = []
        for i, seq in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
            if i:
                time.sleep(4)
            for letter in seq:
                arm = arms[letter]
                start = time.perf_counter()
                arm.advance(repeats)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000 / repeats
                results[letter].append([ms, arm.phase_times[-1]])
                print(letter, arm.cursor, ms, flush=True)
                validate(arm, ref, letter)
    (folder / f"{opt}.json").write_text(
        json.dumps({"windows": results, "steps": arm.cursor, "seed": 742})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("opt", choices=("adamw", "muon"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repeats", default=8, type=int)
    args = parser.parse_args()
    job.control.settings()
    with torch._dynamo.config.patch(recompile_limit=96), torch.cuda.stream(torch.cuda.Stream()):
        replay(args.opt, args.folder, args.repeats)
