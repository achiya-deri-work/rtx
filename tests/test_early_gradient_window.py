"""Verify live gradient selection against independent D512 backward kernels."""

import json

import pytest
import torch

from benchmarks import early_gradient_window as experiment


@pytest.mark.parametrize("name", experiment.MASKS)
def test_switch(name):
    bits = torch.zeros(8, dtype=torch.bool)
    experiment.set_mask(bits, name)
    assert (
        tuple(k for k, b in zip(experiment.FIELDS, bits, strict=True) if b)
        == experiment.MASKS[name]
    )
    x = torch.randn(12, 4, requires_grad=True)
    left, right = experiment.Fork.apply(x, experiment.qkv_rows(bits, 4))
    y = experiment._Value.apply(left * 2, right * 3)
    assert torch.equal(y, x * 2)
    (dx,) = torch.autograd.grad(y.sum(), x)
    for key, rows in (("qk_dw", dx[:8]), ("v_dw", dx[8:])):
        assert (rows == (3 if key in experiment.MASKS[name] else 2)).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)
def test_graph_masks():
    t = experiment.trial
    a = t.study.tokens.source.config("adamw", 751)
    a.plans = json.loads(t.packed.plan_bytes(512, "adamw", overlap=True))
    a.bits = torch.zeros(8, dtype=torch.bool, device="cuda")

    def layers(model):
        b = model.layers[0]
        return b.self_attn.qkv_proj, b.self_attn.out_proj, b.mlp

    def capture(layer, x, dy):
        rules = t.packed.DenseScaleRounding(projection_zero_safe=True)
        fn = torch.compile(
            layer,
            fullgraph=True,
            dynamic=False,
            options={
                "triton.cudagraphs": False,
                "fx_graph_cache": False,
                "post_grad_custom_pre_pass": rules,
            },
        )

        def call():
            out = fn(x)
            return (out, *torch.autograd.grad(out, (x, *layer.parameters()), dy))

        for _ in range(3):
            call()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            buffers = call()
        return g, buffers

    with (
        torch.cuda.stream(torch.cuda.Stream()),
        torch._dynamo.config.patch(recompile_limit=64),
    ):
        mx, nv, live = map(
            layers,
            [
                t.train.build(a, "mx"),
                t.train.build(a, "publish"),
                experiment.build(a, "publish"),
            ],
        )
        x = torch.randn(
            (16, 512, 512), dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        for i, group in enumerate(zip(mx, nv, live, strict=True)):
            dy = torch.randn_like(group[0](x))
            graphs = [capture(layer, x, dy) for layer in group]
            for seed in (751, 752):
                torch.manual_seed(seed)
                with torch.no_grad():
                    x.normal_()
                    dy.normal_(std=0.01)
                    if seed == 752:
                        x[:, ::7].zero_()
                        dy[:, ::5].zero_()
                rng = torch.cuda.get_rng_state()

                def replay(index, rng=rng, graphs=graphs):
                    torch.cuda.set_rng_state(rng)
                    graph, values = graphs[index]
                    graph.replay()
                    return (*values, torch.cuda.get_rng_state())

                m, n = replay(0), replay(1)
                assert not torch.equal(n[0], m[0])
                for name, roles in experiment.MASKS.items():
                    experiment.set_mask(a.bits, name)
                    actual = replay(2)
                    dx = m[1] if ("qkv_dx", "out_dx", "situ_dx")[i] in roles else n[1]
                    if i == 0:
                        qk = m[2] if "qk_dw" in roles else n[2]
                        v = m[2] if "v_dw" in roles else n[2]
                        weights = (torch.cat((qk[:1024], v[1024:])),)
                    else:
                        names = ("out_dw",) if i == 1 else ("gu_dw", "down_dw")
                        weights = tuple(
                            m[j] if key in roles else n[j]
                            for j, key in enumerate(names, 2)
                        )
                    for val, expected in zip(
                        actual, (n[0], dx, *weights, n[-1]), strict=True
                    ):
                        assert torch.equal(val, expected), (i, seed, name)


def test_rebuild(tmp_path):
    from benchmarks import report_gradient_window as report

    report.report(out=tmp_path)
    for file in (
        "summary.csv",
        "screen.csv",
        "ranking.csv",
        "checks.csv",
        "groups.csv",
        "seeds.csv",
        "windows.csv",
        "index.html",
    ):
        assert (report.ROOT / file).read_bytes() == (tmp_path / file).read_bytes()


@pytest.mark.parametrize(
    "error",
    [
        "forward",
        "rng",
        "mask",
        "loss",
        "steps",
        "prefix",
        "after",
        "order",
        "clock",
        "readout",
    ],
)
def test_audit(error):
    from benchmarks import report_gradient_window as report

    root = report.ROOT
    base, s, raw = report.load_screen(root, "adamw", 751)
    d = json.loads((root / "follow/adamw751.json").read_bytes())
    if error == "forward":
        s["results"]["out_dx"]["history"][0][0] += 1
    elif error == "rng":
        s["results"]["out_dx"]["rng"] = "bad"
    elif error == "mask":
        s["masks"]["v_dw"] = ["qk_dw"]
    elif error == "loss":
        s["results"]["native"]["scores"][0][0] = float("nan")
    elif error == "steps":
        d["rows"][2]["step"] += 1
    elif error == "prefix":
        d["history"]["early"][90][2] += 1
    elif error == "after":
        d["history"]["long"][160][1] += 0.001
    elif error == "order":
        d["rows"].reverse()
    elif error == "clock":
        d["rows"][-1]["wall_ms"] = float("nan")
    elif error == "readout":
        d["final"]["mx"]["common"][0] += 0.01
    with pytest.raises(AssertionError):
        report.validate_screen(
            s, base, (report.ref.ROOT / "adamw751.json").read_bytes()
        )
        report.validate_training(d, s, raw, base)
