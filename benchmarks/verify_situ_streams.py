"""Replay the SiTU stream choices using the dense inline rounding pass."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from cutlass import Float32, cute
from torch import Tensor
from torch._inductor import config
from torch.utils.cpp_extension import load

from rtx import experimental_dense_inductor as inline
from rtx.kernels.situ_eden import Prepare

from . import compare_masked_updates as timing
from . import masked_situ_streams as study
from . import report_situ_streams as audit
from . import situ_draw_inputs as inputs

train = study.train
base = audit.base
CASES = ("mx", "nn", "fixed", "fixed_dx", "fixed_dw", "plain", "nearest")


class Nearest(Prepare):
    def __init__(self, base):
        super().__init__(*base._compile_key)
        self._compile_key = (*self._compile_key, "half_down")

    @cute.jit
    def scale_draws(self, unused, i):
        return (Float32(0.5), Float32(0.5), Float32(0.5), Float32(0.5))


@torch.library.custom_op(
    "rtx_study::nearest_scale_pair", mutates_args=(), device_types="cuda"
)
def nearest(
    first: list[Tensor],
    second: list[Tensor],
    seeds: Tensor,
    index: int,
    start: int,
    other: int,
    gate: bool,
    tile: str,
) -> list[Tensor]:
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.situ_partner_tile import DenseJoint

    if tile != "64x32x128" or len(first) != 6 or len(second) != 6:
        raise ValueError("Expected the matched dense SiTU plan")
    key = inline._key(seeds, index, first[0].device)

    def bind(values, mode):
        if values[0].device != key.device or values[0].data_ptr() % 8:
            raise ValueError("Invalid operand")
        return inline.dense._join_spec(
            *values,
            key,
            mode,
            16,
            16,
            True,
            1,
            None,
            0,
            False,
            16,
            seed_rounder=Nearest,
        )

    a, m, k, params, out = bind(first, "partner_z_gu" if gate else "partner_z")
    b, m2, k2, params2, out2 = bind(second, "partner_z")
    launch(
        DenseJoint(a, b, m, k, m2, k2, *inline.dense._JOINT_TILES[tile]),
        m,
        k,
        *params,
        *params2,
    )
    return [*out, *out2]


nearest.register_fake(inline._fake_pair)


def build(a, key):
    model = train.build(a, key)
    if a.grad in ("nn", "mx", "nearest"):
        return model
    last = model.layers[-1]
    last.mlp = inputs.Dense(last.mlp, False, a.plans["situ"])
    gen = torch.Generator(device="cuda").manual_seed(100000 + a.seed)
    bank = torch.cat(
        [torch.rand((4, 128), device="cuda", generator=gen) for _ in model.layers]
    )
    if a.grad == "plain":
        bank.fill_(1)
    last.mlp.register_buffer("bank", bank, persistent=False)
    return model


class Rules:
    def __init__(self, mode):
        self.mode = mode
        self.round = inline.DenseScaleRounding()
        self.changed = 0

    def __call__(self, graph):
        self.round(graph)
        pairs = [n for n in graph.nodes if n.target == inline._pair._opoverload]
        if not pairs or self.mode in ("nn", "mx"):
            return
        assert len(pairs) == 12
        if self.mode == "nearest":
            for node in pairs:
                inline._replace(node, nearest, node.args)
                self.changed += 1
            return
        (anchor,) = [n for n in graph.nodes if n.target == inputs.mark._opoverload]
        dy, bank = anchor.args
        assert bank.op == "placeholder" and bank.meta["val"].shape == (24, 128)
        anchor.replace_all_uses_with(dy)
        graph.erase_node(anchor)
        used = set()
        for node in pairs:
            first, second, _, index, _, _, gate, _ = node.args
            assert index in (0, 3, 6, 9, 12, 15)
            block = 5 - index // 3
            for direction, values, slot in (
                ("fixed_dx", first, 2 if gate else 1),
                ("fixed_dw", second, 3 if gate else 0),
            ):
                if self.mode not in ("fixed", "plain", direction):
                    continue
                row = 4 * block + slot
                assert row not in used
                used.add(row)
                with graph.inserting_after(bank):
                    signs = graph.call_function(
                        torch.ops.aten.select.int, (bank, 0, row)
                    )
                    signs.meta["val"] = bank.meta["val"][row]
                old = values[3]
                assert old.meta["val"].shape == (128,)
                old.replace_all_uses_with(signs)
                self.changed += 1
        graph.eliminate_dead_code()
        graph.lint()


def run(opt, root):
    with (
        patch.object(base, "DOWN_MODES", audit.MODES),
        patch.object(base, "DOWN_STUDY", audit.SOURCES),
    ):
        ref = base.training(root, opt, 741, down=True)
    archive = base.audit.phase.load_pair(base.audit.phase.DEFAULT, opt, 741)["mm"][1]
    assert archive["device"] == str(
        torch.cuda.get_device_properties(0).uuid
    ) and archive["torch"] == str(torch.__version__)
    ref["mx"] = {"history": archive["history"]["A"]}
    a = SimpleNamespace(
        opt=opt,
        seed=741,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((study.split.phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
    )
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == archive["data"]
    held = ids[a.steps :]
    assert train.job.digest([held]) == archive["validation"]
    counts = {}

    def create(mode):
        cfg = deepcopy(a)
        cfg.grad = mode
        cfg.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
        torch.compiler.reset()
        rewrite = Rules(mode)
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            arm = train.DecoderArm(
                cfg, "mx" if mode == "mx" else "publish", ids, model_factory=build
            )
        assert arm.init == archive["init"]
        counts[mode] = {**rewrite.round.counts, "changes": rewrite.changed}
        print(mode, counts[mode], flush=True)
        if mode != "mx":
            assert (
                rewrite.round.counts["situ"] == 6
                and rewrite.round.counts["projections"] == 12
            )
            assert rewrite.changed == {"nn": 0, "fixed": 24, "plain": 24}.get(mode, 12)
        return arm

    def check(arms):
        for tag, arm in arms.items():
            train.verify(arm, opt)
            assert arm.history == ref[tag]["history"][: arm.cursor], (tag, arm.cursor)
            if tag != "mx":
                assert torch.equal(arm.rng, arms["nn"].rng)
            if arm.cursor == 524:
                assert all(torch.isfinite(t).all() for t in arm.opt.state())
        return {k: t.check(held) for k, t in arms.items()}

    record = timing.interleave(CASES, opt == "adamw", create, check)
    record.update(
        counts=counts,
        source={
            **study.hashes(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(Path, (__file__, inputs.__file__, timing.__file__))
            },
        },
        compiler=sha256(Path(inline.__file__).read_bytes()).hexdigest(),
        **{
            k: archive[k]
            for k in ("device", "torch", "init", "seed", "opt", "data", "validation")
        },
    )
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.opt, a.root)
        with (a.root / f"updates_{a.opt}.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
