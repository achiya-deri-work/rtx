"""Require unmodified slices, geometry and independent interval measurements."""

import operator

import pytest
import torch
from torch._inductor import inductor_prims as prims

from benchmarks.report_situ_seed_transfer import boundaries, saved_bytes
from benchmarks.situ_partner_rng import TrainingSeeds


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "extra_use",
        "bad_grid",
        "nonuniform",
        "foreign_tile",
        "reverse",
        "shared_lookup",
        "wrong_role",
    ],
)
def test_seed_split(change):
    g = torch.fx.Graph()
    x = g.placeholder("x")
    seeds = g.call_function(prims.seeds, (3, torch.device("cuda:0")))
    seed = g.call_function(prims.lookup_seed, (seeds, 1))
    size = 512 * 32
    sizes = [512] + [size] * 4
    rand = g.call_function(
        prims.random,
        ([sum(sizes)], seed, "randn" if change == "nonuniform" else "rand"),
    )
    split = g.call_function(torch.ops.aten.split_with_sizes.default, (rand, sizes))
    sign = g.call_function(operator.getitem, (split, 0))
    sign.meta["val"] = torch.empty(512, device="meta")

    def operand(i):
        part = g.call_function(operator.getitem, (split, i))
        view = g.call_function(torch.ops.aten.view.default, (part, [512, 32]))
        view.meta["val"] = torch.empty(512, 32, device="meta")
        tmp = g.placeholder(f"tmp{i}")
        cols = 64 if change == "bad_grid" and i == 4 else 32
        tmp.meta["val"] = torch.empty(512, cols, device="meta", dtype=torch.bfloat16)
        return [x, x, x, sign, tmp, x, view]

    first = operand(1)
    outputs = []
    for idx, kind in enumerate(("projection", "gate_up")):
        left = first if idx == 0 else operand(3)
        right = operand(2 if idx == 0 else 4)
        outputs.append(
            g.call_function(
                torch.ops.rtx_experimental.situ_join_pair.default,
                (
                    left,
                    right,
                    1,
                    kind,
                    "16x16",
                    "16x16",
                    0,
                    change == "reverse",
                    "other" if change == "foreign_tile" else "64x64x256",
                ),
            )
        )
    if change == "extra_use":
        outputs.append(first[-1])
    if change == "shared_lookup":
        outputs.append(seed)
    g.output(tuple(outputs))
    rewrite = TrainingSeeds(("routed",) if change == "wrong_role" else ("shared",))
    rewrite(g)
    g.lint()
    if change == "none":
        assert rewrite.counts == {"shared": 1, "bytes": size * 4 * 4}
        assert list(rand.args[0]) == [512]
        assert outputs[0].args[2:5] == (1, 512, 512 + size)
        assert outputs[1].args[2:5] == (1, 512 + 2 * size, 512 + 3 * size)
        assert split not in g.nodes
    else:
        assert not rewrite.counts and split in g.nodes
        assert list(rand.args[0]) == [sum(sizes)]


def test_lengths():
    for bank, tokens, expected in [
        ([64, 4096, 8, 1024, 128], 32768, 838868992),
        ([128, 1024, 4, 768, 128], 32768, 511713280),
        ([128, 2048, 4, 768, 128], 65536, 1023418368),
    ]:
        assert saved_bytes({"bank": bank, "tokens": tokens, "depth": 4}) == expected


def test_boundary_reconstruction():
    block = {
        "graph_ms": [30.0] * 32,
        "gaps_us": [10.0] * 31,
        "first_us": 5.0,
        "last_us": 5.0,
        "wall_ms": 30.015,
    }
    rec = {
        "repeats": 32,
        "tokens": 32768,
        "groups": [{"mx": [30.01] * 4} for _ in range(4)],
        "boundaries": {"mx": [block] * 16},
    }
    result = boundaries(rec, "mx")
    assert result["outside_graph_us"] == 10
    assert result["wall_extra_us"] == pytest.approx(5)
    rec["groups"][2]["mx"][0] = 30.0
    with pytest.raises(ValueError, match="reconstruct"):
        boundaries(rec, "mx")
