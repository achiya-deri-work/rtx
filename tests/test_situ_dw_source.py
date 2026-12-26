"""Verify E32 equalization, slot order, bytes and non-dW rounding on graph replay."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_dw_source as study


@gpu
@pytest.mark.parametrize(
    "m,mode,tile", [(16384, "n_1", "64x32x128"), (32768, "v_1", "64x64x256")]
)
def test_exact_partner(m, mode, tile):
    # Choose inputs whose original forward encoding is lossless. This gives a
    # byte oracle for the entire gather/RHT/4-or-6/rounding operation.
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(135)

        def rand(*shape):
            return torch.rand(*shape, device="cuda")

        ids = torch.arange(m, device="cuda", dtype=torch.int32) % (m // 4)
        src = rand(m // 4, 512).bfloat16()
        table = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda", dtype=torch.bfloat16
        )
        table = torch.cat([table, -table])
        q = torch.empty((m, 256), dtype=torch.uint8, device="cuda")
        outer = torch.full((1,), 1 / 128, device="cuda")
        scales = torch.full((m, 32), 128.0, device="cuda").to(torch.float8_e4m3fn)
        key = torch.tensor([67147], device="cuda")
        tw = rand(8192, m // 512).bfloat16()
        tx = rand(m, 16).bfloat16()
        r = rand(m) + 1
        w = [src, ids, outer, rand(128), tw, tw.amax().float().view(1), key]
        packed = [q, scales, *w[2:]]
        x = [tx, tx.amax().float().view(1), key, rand(1)]

        def run():
            v = (0, 918016, 655872)
            return (
                study.restore.restore(packed, x, *v, r, mode),
                study.raw(w, x, *v, r, mode),
                study.rng.partner_seed(packed, x, *v, True, tile, 32),
                study.raw(w, x, *v, r, tile),
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            a, b, c, d = run()
        for step in range(3):
            key.add_(3381)
            tok = torch.randperm(m, device="cuda") % (m // 4)
            ids.copy_(tok)
            t = torch.randint(0, 16, src.shape, device="cuda", dtype=torch.uint8)
            t[::7] = 0
            magnitude = 2.0 ** torch.randint(-4, 5, (m // 4,), device="cuda")
            src.copy_(table[t.long()] * magnitude[:, None])
            r.copy_(magnitude[tok])
            w[3].uniform_()
            q.copy_((t[:, ::2] | (t[:, 1::2] << 4))[tok])
            for grid, maximum in ((tw, w[5]), (tx, x[1])):
                grid.uniform_().mul_((0, 1e-10, 1)[step])
                maximum.copy_(grid.amax().float())
            before = x[3].clone()
            graph.replay()
            assert torch.equal(x[3], before)
            for ref, actual in ((a, b), (c, d)):
                for i, (lhs, rhs) in enumerate(zip(ref, actual, strict=True)):
                    assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8)), i


@pytest.mark.parametrize(
    "field", ["seed", "rng", "data", "norm", "state", "step", "nan"]
)
def test_trajectory_pairing(field):
    from benchmarks import report_situ_dw_source as check

    row = check.load(check.ROOT / "8192/731.json")
    ref = check.load(check.study.parent.ROOT / "8192/731.json")
    arm = row["direct"]
    if field == "seed":
        row["seed"] = 732
    elif field == "rng":
        arm["records"][3]["rng"] = "bad"
    elif field == "data":
        row["hashes"].reverse()
    elif field == "norm":
        arm["history"][0][2] += 1e-6
    elif field == "state":
        arm["records"][1]["state"] = ref["selected"]["records"][1]["state"]
    elif field == "step":
        arm["records"].pop()
    elif field == "nan":
        arm["records"][2]["common"][1] = float("nan")
    with pytest.raises(AssertionError):
        list(check.scores(row, ref, 8192, 731, False))


def test_timing_guards():
    from benchmarks import report_situ_dw_source as check

    for t in (4096, 8192):
        row = check.load(check.ROOT / str(t) / "timing.json")
        assert len(list(check.timings(row, t))) == 12
        row["draws"][0]["direct"][1] += 1e-4
        with pytest.raises(AssertionError):
            list(check.timings(row, t))
        row = check.load(check.ROOT / str(t) / "timing.json")
        row["groups"][0]["mx"].pop()
        with pytest.raises(AssertionError):
            list(check.timings(row, t))


def test_regenerate_direct(tmp_path):
    from benchmarks import report_situ_dw_source as check

    for t in (4096, 8192):
        (tmp_path / str(t)).symlink_to(
            (check.ROOT / str(t)).resolve(), target_is_directory=True
        )
    result = check.report(tmp_path)
    assert len(result) == 16
    for name in ("timing.csv", "summary.csv", "scores.csv"):
        assert (tmp_path / name).read_bytes() == (check.ROOT / name).read_bytes()
