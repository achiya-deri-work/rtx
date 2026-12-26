"""Make the 18 Inductor seeds of the masked D512 backward explicit for replay."""

import operator
from collections import Counter
from dataclasses import dataclass, field

import torch
from torch._inductor import inductor_prims as prims

from . import situ_projection_rng as direct
from . import train_masked_dense as train

ROLES = ("sign", "situ", "o", "qkv")


@torch.library.custom_op("rtx_study::mark_draws", mutates_args=(), device_types="cuda")
def mark(dy: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    raise RuntimeError("The replay pass must consume the explicit draw bank")


@mark.register_fake
def fake(dy, bank):
    return torch.empty_like(dy)


class _Anchor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bank):
        ctx.save_for_backward(bank)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, dy):
        return mark(dy, ctx.saved_tensors[0]), None


class Dense(train.Dense):
    def forward(self, x):
        return _Anchor.apply(super().forward(x), self.bank)


def build(a, key):
    m = train.build(a, key)
    last = m.layers[-1]
    last.mlp = Dense(last.mlp, False, a.plans["situ"])
    last.mlp.register_buffer(
        "bank", torch.zeros(36, dtype=torch.int64, device="cuda"), persistent=False
    )
    return m


@dataclass
class Explicit:
    roles: list = field(default_factory=list)

    def __call__(self, graph):
        marks = [
            n for n in graph.nodes if n.target == torch.ops.rtx_study.mark_draws.default
        ]
        if not marks:
            return
        (anchor,) = marks
        dy, bank = anchor.args
        assert bank.op == "placeholder" and bank.meta["val"].shape == (36,)
        anchor.replace_all_uses_with(dy)
        graph.erase_node(anchor)
        (seeds,) = [n for n in graph.nodes if n.target == prims.seeds]
        assert seeds.args[0] == 18, seeds.args
        roles = [None] * 18
        for lookup in list(seeds.users):
            assert lookup.target == prims.lookup_seed
            i = lookup.args[1]
            (rand,) = lookup.users
            assert rand.target == prims.random and rand.args[2] == "rand"
            (branch,) = rand.users
            if branch.target == torch.ops.aten.split_with_sizes.default:
                assert list(branch.args[1]) == [512, 262144, 262144, 1310720, 1310720]
                assert all(p.target == operator.getitem for p in branch.users)
                parts = {p.args[1]: p for p in branch.users}
                assert set(parts) == set(range(5))
                signs = parts[0]
                with graph.inserting_before(branch):
                    coin = graph.call_function(prims.lookup_seed, (bank, 18 + i))
                    coin.meta = lookup.meta.copy()
                    short = graph.call_function(
                        prims.random, ([512], coin, "rand"), rand.kwargs
                    )
                    short.meta = signs.meta.copy()
                signs.replace_all_uses_with(short)
                graph.erase_node(signs)
                roles[i] = "situ"
            else:
                match = direct.match(branch)
                assert match is not None and match[1] == i, branch.args
                roles[i] = {524544: "o", 1573120: "qkv"}[match[2]]
            lookup.update_arg(0, bank)
        graph.erase_node(seeds)
        assert Counter(roles) == {"situ": 6, "qkv": 6, "o": 6}, roles
        assert not self.roles or self.roles == roles
        self.roles = roles
        graph.lint()


def draw(generator, number):
    limits = torch.iinfo(torch.int64)
    return torch.randint(
        limits.min,
        limits.max,
        (18,),
        device="cuda",
        dtype=torch.int64,
        generator=generator.manual_seed(number),
    )


def fill(bank, a, b, roles, mask):
    if not roles:
        assert mask == 0
        bank.copy_(a.repeat(2))
        return
    flags = [bool(mask & (1 << ROLES.index(role))) for role in roles]
    flags += [bool(mask & 1)] * 18
    bank.copy_(
        torch.where(torch.tensor(flags, device=bank.device), b.repeat(2), a.repeat(2))
    )
