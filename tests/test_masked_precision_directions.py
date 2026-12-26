"""Check phase attribution and fixed-upstream gradients through the study bridge."""

import json
from types import SimpleNamespace

import pytest
import torch

from benchmarks import masked_precision_directions as study
from benchmarks import masked_precision_gradients as split
from benchmarks import report_masked_precision_directions as report
from benchmarks import report_masked_precision_gradients as gradients


def test_gradient_labels_select_the_intended_axis():
    effect = gradients.effects({"nn": 1.0, "mn": 0.9, "nm": 0.8, "mm": 0.75})
    assert effect["dx"] == pytest.approx(-0.1)
    assert effect["dw"] == pytest.approx(-0.2)
    assert effect["both"] == pytest.approx(-0.25)
    assert effect["interaction"] == pytest.approx(0.05)


def test_ordered_effects_split_interaction():
    effects = report.contrasts({"mm": 1.0, "mn": 1.1, "nm": 1.4, "nn": 1.7})
    assert effects["forward_mx_grad"] == pytest.approx(0.4)
    assert effects["grad_mx_forward"] == pytest.approx(0.1)
    assert effects["interaction"] == pytest.approx(0.2)
    assert effects["forward_mean"] == pytest.approx(0.5)
    assert effects["grad_mean"] == pytest.approx(0.2)
    assert effects["both"] == pytest.approx(0.7)


def test_value_uses_only_requested_derivative():
    x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
    y = study.Value.apply((x * x).detach(), x * 3)
    assert torch.equal(y, x * x)
    dy = torch.tensor([2.0, -4.0, 5.0])
    (dx,) = torch.autograd.grad(y, x, dy)
    assert torch.equal(dx, 3 * dy)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires an SM120 training GPU",
)
@pytest.mark.parametrize(
    "key,grad", [("mx", "nn"), ("publish", "mm"), ("publish", "mn"), ("publish", "nm")]
)
@pytest.mark.parametrize("compiled", [False, True])
def test_native_outputs_and_selected_gradients(key, grad, compiled):
    args = SimpleNamespace(
        seed=741,
        plans=json.loads((study.ROOT / "d512" / "plans.json").read_bytes()),
        cross=True,
        grad=grad,
    )

    def layers(model):
        block = model.layers[0]
        return block.self_attn.qkv_proj, block.self_attn.out_proj, block.mlp

    def prepare(layer):
        if compiled:
            return torch.compile(
                layer,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
        return layer

    with (
        torch.cuda.stream(torch.cuda.Stream()),
        torch._dynamo.config.patch(recompile_limit=48),
    ):
        mixed = grad[0] != grad[1]
        models = [study.train.build(args, k) for k in ("mx", "publish")] + [
            (split if mixed else study).build(args, key)
        ]
        x = torch.randn(
            (16, 512, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for group in zip(*(layers(m) for m in models), strict=True):
            mx, nv, c = map(prepare, group)
            dy = torch.randn_like(mx(x))

            def backward(layer, dy):
                y = layer(x)
                grads = torch.autograd.grad(y, (x, *layer.parameters()), dy)
                return (y, *grads, torch.cuda.get_rng_state())

            rng = torch.cuda.get_rng_state()
            ref = {}
            for name, layer in (("m", mx), ("n", nv)):
                torch.cuda.set_rng_state(rng)
                ref[name] = backward(layer, dy)
            torch.cuda.set_rng_state(rng)
            actual = backward(c, dy)
            assert not torch.equal(ref["m"][0], ref["n"][0])
            expected = (
                ref["m" if key == "mx" else "n"][0],
                ref[grad[0]][1],
                *ref[grad[1]][2:-1],
                ref["n" if "n" in grad else "m"][-1],
            )
            for value, target in zip(actual, expected, strict=True):
                assert torch.equal(value, target)


@pytest.mark.parametrize("module", [report, gradients])
def test_rebuild_from_archives(module, tmp_path):
    for file in module.DEFAULT.glob("*.json"):
        (tmp_path / file.name).symlink_to(file.resolve())
    module.report(tmp_path)
    names = (
        ["paired.csv", "means.csv", "late.csv"]
        if module is gradients
        else ["paired.csv", "means.csv"]
    )
    if module is report:
        names.append("index.html")
    for name in names:
        assert (tmp_path / name).read_bytes() == (module.DEFAULT / name).read_bytes()


@pytest.mark.parametrize(
    "module,label,field",
    [(report, "cross", "rng"), (gradients, "mn", "data"), (gradients, "mm", "history")],
)
def test_reject_mismatched_archive(module, label, field, tmp_path):
    name = f"adamw741_{label}.json"
    for file in module.DEFAULT.glob("adamw741_*.json"):
        out = tmp_path / file.name
        if file.name == name:
            row = json.loads(file.read_bytes())
            if field == "rng":
                row[field]["A"] = "0" * 64
            elif field == "history":
                row[field][-1][0] += 0.1
            else:
                row[field] = "0" * 64
            out.write_text(json.dumps(row))
        else:
            out.symlink_to(file.resolve())
    with pytest.raises(AssertionError):
        module.load_pair(tmp_path, "adamw", 741)
