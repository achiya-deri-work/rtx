"""Single-site sign generation and equalizer in the E32 benchmark only."""

import operator
from functools import lru_cache
from pathlib import Path

import torch
from torch._inductor import inductor_prims as prims
from torch._inductor.pattern_matcher import stable_topological_sort


@lru_cache(maxsize=1)
def prepare():
    from torch.utils.cpp_extension import load

    if not str(torch.__version__).startswith("2.15.0+cu132"):
        raise RuntimeError(
            "This benchmark needs the audited Torch 2.15 CUDA 13.2 randint lowering"
        )
    load(
        name="rtx_study_e32_seed_215",
        sources=[str(Path(__file__).with_suffix(".cu").resolve())],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_120,code=sm_120"],
        is_python_module=False,
    )


@torch.library.custom_op(
    "rtx_study::e32_seed",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.nondeterministic_seeded,),
)
def seed(
    eq: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.rtx_study._e32_seed_impl(eq, w)


@seed.register_fake
def fake(eq, w):
    return eq.new_empty(1, dtype=torch.int64), eq.new_empty(512), torch.empty_like(eq)


def rewrite(graph):
    (keys,) = [n for n in graph.nodes if n.target == prims.seeds]
    (rand,) = [n for n in graph.nodes if n.target == prims.random]
    lookup = rand.args[1]
    assert (
        keys.args[0] == 1
        and lookup.target == prims.lookup_seed
        and lookup.args == (keys, 0)
    )
    assert (
        list(rand.args[0]) == [512]
        and rand.args[2] == "rand"
        and len(lookup.users) == 1
    )
    assert len(keys.users) == 3 and all(
        n is lookup or n.target == torch.ops.rtx_study.partner_seed.default
        for n in keys.users
    )
    (hidden,) = [
        n
        for n in graph.nodes
        if n.target == torch.ops.rtx_experimental.situ_product.default
        and n.args[6].startswith("adjoint_")
    ]
    eq = hidden.args[5][0]
    assert (
        eq.target == torch.ops.aten.mul.Tensor and not eq.kwargs and len(eq.args) == 2
    )
    assert all(n.meta["val"].shape == eq.meta["val"].shape for n in eq.args)
    with graph.inserting_before(rand):
        joint = graph.call_function(torch.ops.rtx_study.e32_seed.default, eq.args)
        joint.meta["val"] = tuple(n.meta["val"] for n in (keys, rand, eq))
        for i, old in enumerate((keys, rand, eq)):
            new = graph.call_function(operator.getitem, (joint, i))
            new.meta["val"] = old.meta["val"]
            old.replace_all_uses_with(new)
    for old in (rand, lookup, keys, eq):
        graph.erase_node(old)
    stable_topological_sort(graph)
    graph.lint()
