"""Search accounting and replay checks for the fullgraph decoder study."""

import json
from pathlib import Path

import pytest
import torch

from benchmarks import profile_tail_thorough as study

space = study.space
ROOT = Path(__file__).resolve().parents[1] / study.study.full.report.ROOT


@pytest.mark.parametrize(
    "name",
    (
        "d512-m8-1",
        "d512-m16-1",
        "d512-m32-0",
        "d1024-m32-0",
        "d1024-m32-1",
        "d1024-a16-0",
    ),
)
def test_ranked_search(name):
    ref = json.loads((ROOT / f"{name}.json").read_text())
    for mode, role in study.tuning.ROLES:
        base = space.base(ref, mode, role)
        first = space.propose(base, mode, role, 24)
        assert first[0] == base
        if role == "rope":
            assert len(first) == 25
            continue
        second = space.propose(base, mode, role, 8, first, first[1:5])
        assert len(first) == 24 and len(second) == 8
        assert len({json.dumps(p, sort_keys=True) for p in first + second}) == 32
        assert any(sum(p[k] != v for k, v in base.items()) > 1 for p in first + second)
        if mode == "nv" and role == "situ":
            for p in first + second:
                space.nv_plan(p, study.study.selected(ref, "nv"))


def test_decision():
    anchor = {"forward": 1, "backward": 8}
    order = [0, 1, 1, 0, 1, 0, 0, 1]
    rows = []
    for i, p in enumerate(space.propose(anchor, "shared", "rope", 24)):
        time = 99 if i == 1 else 100
        rows.append(
            {
                "plan": p,
                "samples": [[j, time if j else 100] for j in order],
                "ratio": 100 / time,
                "errors": [0.0] * 5,
            }
        )
    for i in range(4):
        rows[i].update(
            fresh_errors=[0.0] * 5, confirmed=[100 / 99 if i == 1 else 1.0] * 8
        )
    groups = [
        [[i, 99 if i == 1 else 100] for i in (0, 1, 2, 3, 3, 2, 1, 0)] for _ in range(8)
    ]
    r = {"rows": rows, "finalists": [0, 1, 2, 3], "choice": 1, "confirmation": groups}
    assert study.winner(r, anchor, "shared", "rope") == rows[1]["plan"]
    rows[1]["fresh_errors"][0] = 0.006
    with pytest.raises(ValueError, match="Invalid winner"):
        study.winner(r, anchor, "shared", "rope")
    r["choice"] = 0
    assert study.winner(r, anchor, "shared", "rope") == anchor
    groups[2][0][1] = 200
    with pytest.raises(ValueError, match="Invalid confirmation"):
        study.winner(r, anchor, "shared", "rope")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_random_replay():
    t = study.tuning
    with torch.cuda.stream(torch.cuda.Stream()):

        def capture():
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                y = torch.rand(256, device="cuda")
            return g, (y,)

        a, b = capture(), capture()
        t.timed([a, b], [0, 1, 1, 0], 4)
        assert t.errors(t.replay(a, 811), t.replay(b, 811)) == [0.0]
        with pytest.raises(ValueError, match="RNG mismatch"):
            t.errors(t.replay(a, 811), t.replay(b, 817))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_deployed_rope(rows):
    torch.manual_seed(471)
    args, extra, grad = study.tuning.inputs("shared", "rope", 2048, 512, 1280, 471)
    original = space.rope.launch

    def call(bwd):
        y = space.rope.Pair.apply(*args, *extra, bwd)
        return (*y, *torch.autograd.grad(y, args, grad))

    ref = call(8)
    with space.dispatch({"rope": {"forward": rows, "backward": 16}}):
        result = call(16)
    assert original is space.rope.launch
    for a, b in zip(ref[:-1], result[:-1], strict=True):
        assert torch.equal(a, b)
    torch.testing.assert_close(
        ref[-1].float(), result[-1].float(), rtol=0.01, atol=1.0e-4
    )
