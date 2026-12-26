"""Train E128 with learned, differentiable conditioning before log-sigmoid."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from rtx._routing_reference import sigmoid_router_log_affinities
from rtx.routing import BalancedRouter

from . import train_parallel_qb as study
from .compare_masked_updates import interleave
from .parallel_qb import bounded_tie, build, hard, ref

large = study.large
KEYS = ("base", "rms", "center", "expert", "sharp", "soft", "offset")
ROOT = Path("docs/nvfp4_goal/bidi_phases/pools/learning")


def transform(z, log_scale, bias, mode, dim):
    # Retain the existing trainable scalar and its original initialization.
    if mode in ("soft", "offset"):
        gain = log_scale.float().exp() * (0.5 if mode == "soft" else 1.0)
        shift = bias.float() - (2.0 if mode == "offset" else 0.0)
        return torch.nn.functional.logsigmoid(
            z * gain.expand(z.shape[0], 1) + shift.expand(z.shape[0], 1)
        )
    if mode == "expert":
        y = z.view(-1, 512, z.shape[1])
        y = y - y.mean(dim=1, keepdim=True)
        y = y * torch.rsqrt(y.square().mean(dim=1, keepdim=True) + 0.01 * dim)
        y = y.view_as(z)
    else:
        y = z - z.mean(dim=-1, keepdim=True) if mode == "center" else z
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 0.01 * dim)
    gain = log_scale.float().exp() * (math.sqrt(dim) * (2 if mode == "sharp" else 1))
    return torch.nn.functional.logsigmoid(
        y * gain.expand(z.shape[0], 1) + bias.float().expand(z.shape[0], 1)
    )


def affinity(mode):
    mode = mode.removesuffix("_one")
    if mode == "base":
        return BalancedRouter.log_affinities

    def forward(self, x):
        assert self.affinity_precision == "bf16_fp32"

        def condition(z, s, b):
            return transform(z, s, b, mode, self.router_dim)

        with torch.autocast(device_type=x.device.type, enabled=False):
            return sigmoid_router_log_affinities(
                *self._affinity_inputs(x),
                rms_epsilon=self.rms_epsilon,
                precision=self.affinity_precision,
                _affine=condition,
            )

    return forward


@torch.no_grad()
def snapshot(arm, plans, key):
    gains = []
    for layer in arm.model.layers:
        router = layer.mlp.router
        gains.append(
            [
                float(router.logit_scale.exp())
                * math.sqrt(router.router_dim)
                * (2 if key == "sharp" else 0.5 if key == "soft" else 1),
                float(router.score_bias)
                - (2 if key.removesuffix("_one") == "offset" else 0),
            ]
        )
    records = []
    active = []
    for p in plans:
        if not (p.loads == 256).all() or any(torch.equal(p.scores, x) for x in active):
            continue
        active.append(p.scores)
        x = p.scores
        assert torch.isfinite(x).all()
        ids = p.current % 128
        assert (ids.sort(1).values.diff(dim=1) > 0).all()
        assert (p.current.flatten().bincount(minlength=512) == 256).all()
        _, loads = p.initialize_op(x)
        top = x.topk(5, dim=1).values
        records.append(
            {
                "rounds": int(p.phase),
                "surplus": int((loads - 256).clamp_min(0).sum()),
                "mass": float(x.gather(1, ids).sum(1).mean()),
                "top": float(top[:, :4].sum(1).mean()),
                "gap": float((top[:, 3] - top[:, 4]).mean()),
                "row_error": float((x.sum(1) - 4).abs().mean()),
            }
        )
    assert len(records) == 4, (len(records), len(plans))
    return {"gains": gains, "records": records}


def run(board, keys, long_run=False, *, matched=False, seed=741):
    old = json.loads((ROOT / f"learn128nv{board}.json").read_bytes())
    if matched:
        assert long_run and keys == ["mx", "nv"]
        expected = None
        if seed == 741:
            expected = json.loads(
                (ROOT.parent / "conditioning" / f"biasone{board}.json").read_bytes()
            )
        control, reference = "nv", "offset_one"
    else:
        expected = old
        control, reference = "base", "nv4"

    def mode(k):
        return "offset_one" if matched else k

    opt = large.OPTS[board]
    if seed != 741:
        assert long_run and seed in (742, 743)
        if not matched:
            assert keys == ["base", "offset_one"]
            expected = json.loads(
                (ROOT.parent / "conditioning" / f"m{seed}{board}.json").read_bytes()
            )
            control, reference = "offset_one", "nv"
        prior = json.loads((study.ROOT / f"{opt}{seed}.json").read_bytes())
        for field in ("device", "torch", "validation", "opt"):
            assert prior[field] == old[field]
        old = dict(old, init=prior["init"], seed=seed)
    reverse = bool(board) ^ (seed == 742)
    a = large.configure(opt, seed, 32)
    if long_run:
        assert len(keys) == 2
        a.steps = 3000
    ids, task = large.batches(large.audit.TOKENS, a)
    held = ids[a.steps :]
    if seed != 741:
        assert large.job.digest(ids[: prior["steps"]].split(64)) == prior["data"]
        assert prior["task"]["mask_seed"] == task["mask_seed"]
    assert large.job.digest([held]) == old["validation"]
    assert str(torch.cuda.get_device_properties(0).uuid) == old["device"]
    assert old["recipe"] == study.LATE["short_bins"]
    assert old["torch"] == str(torch.__version__)
    plans = {k: [] for k in keys}
    states = []
    common = {}
    recipes = {
        k: {**old["recipe"], "steps": 1} if mode(k).endswith("_one") else old["recipe"]
        for k in keys
    }

    def factory(key, save):
        def make(x, k, qb, rounds, *args, **kw):
            assert x.shape == (32768, 128) and (k, qb, rounds) == (4, 5, 64)
            plan = build(x, 4, **recipes[key])
            if save:
                plans[key].append(plan)
            return study.Checked(plan, 4)

        return make

    def create(key):
        with (
            patch.object(hard, "HardRoutingPlan", factory(key, True)),
            patch.object(BalancedRouter, "log_affinities", affinity(mode(key))),
        ):
            arm = (
                large.job.Arm(a, "mx", ids)
                if key == "mx"
                else large.packed.create(a, ids, "grouped")
            )
        assert arm.init == old["init"]
        large.verify_model(arm, key != "mx")
        large.audit.check(arm)
        print("plans", key, len(plans[key]), flush=True)
        return arm

    def validate(arms, validation=held):
        scores = {}
        state = {}
        for key, arm in arms.items():
            torch.cuda.set_rng_state(arm.rng)
            large.audit.check(arm)
            if not matched:
                assert torch.equal(arm.rng, arms[keys[0]].rng)
            if len(states) < 10:
                state[key] = snapshot(arm, plans[key], mode(key))
            with (
                patch.object(hard, "HardRoutingPlan", factory(key, False)),
                patch.object(BalancedRouter, "log_affinities", affinity(mode(key))),
            ):
                scores[key] = large.audit.measure(arm.fn, validation)
        if matched and seed != 741 and validation.shape[0] == 128:
            with (
                patch.object(hard, "HardRoutingPlan", factory("mx", False)),
                patch.object(BalancedRouter, "log_affinities", affinity("offset_one")),
            ):
                common["nv_weights_mx_readout"] = large.common(
                    arms["nv"], arms["mx"], validation, scores["mx"]
                )
            print("common", common, flush=True)
        print(
            "repairs",
            {k: [r["rounds"] for r in v["records"]] for k, v in state.items()},
            flush=True,
        )
        if state:
            states.append(state)
        return scores

    with (
        large.packed.test.setup(opt),
        patch.object(ref, "_deterministic_tie_break", bounded_tie),
    ):
        if long_run:
            from .pool_learning import train

            result = train(a, task, keys, reverse, create, validate)
            if expected is not None:
                assert result["wide"][control] == expected["wide"][reference]
        else:
            result = interleave(keys, bool(board), create, validate)
    if expected is not None:
        assert result["history"][control] == expected["history"][reference][: a.steps]
        assert all(
            s["scores"][control] == o["scores"][reference]
            for s, o in zip(
                result["checks"], expected["checks"][: len(states)], strict=True
            )
        )
    else:
        assert common and result["seed"] == seed
        result.update(common)
    return dict(
        result,
        states=states,
        task=task,
        keys=keys,
        recipe=old["recipe"],
        recipes=recipes,
        opt=opt,
        reverse=reverse,
        **{k: old[k] for k in ("seed", "validation", "device", "init", "torch")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--modes",
        choices=(*KEYS[1:], "base_one", "expert_one", "offset_one"),
        nargs="+",
        default=["rms", "expert"],
    )
    p.add_argument("--long-run", action="store_true")
    p.add_argument(
        "--matched",
        action="store_true",
        help="Pair MXFP8 and NVFP4 with the one-price shifted router for 3K updates",
    )
    p.add_argument("--seed", type=int, choices=(741, 742, 743), default=741)
    a = p.parse_args()
    if a.seed != 741 and not (a.matched or (a.long_run and a.modes == ["offset_one"])):
        p.error("Extra seeds require --matched or --long-run --modes offset_one")
    if len(a.modes) > 2 or len(set(a.modes)) != len(a.modes):
        p.error("Choose one or two distinct comparisons per run")
    if a.out.exists():
        p.error("Choose fresh output")
    large.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = (
            run(a.board, ["mx", "nv"], True, matched=True, seed=a.seed)
            if a.matched
            else run(a.board, ["base", *a.modes], a.long_run, seed=a.seed)
        )
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
