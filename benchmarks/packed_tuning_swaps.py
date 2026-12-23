"""Recombine verified Quick/Thorough plans in isolated caches, keeping Quick as control."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch

from . import tuning_regression as panel

SWAPS = ("balanced_routing", "mxfp8_balanced_experts", "mxfp8_recompute_mlp")
FIXED = ("mxfp8_self_attention", "balanced_router_affinity")
INITIAL = ("QQQ", "TTT", "TQQ", "QTQ", "QQT")
EXTRA = ("QTT", "TQT", "TTQ")


def select(arms, mix):
    if mix not in INITIAL + EXTRA:
        raise ValueError("expected route, expert and shared choices")
    quick, deep = (arms[k]["winners"] for k in ("quick", "thorough"))
    for family in FIXED:
        if any(quick[family][k] != deep[family][k] for k in ("id", "config")):
            raise ValueError(f"endpoints differ on fixed family {family}")
    source = dict.fromkeys(FIXED, "quick")
    source.update({f: "quick" if s == "Q" else "thorough" for f, s in zip(SWAPS, mix)})
    return source


def endpoints(root, case, spec, env):
    """Confirm a new controlled pair without paying for a Balanced search."""
    arms = {}
    for name in ("quick", "thorough"):
        cold = panel.cold_record(case, spec, root, name, env)
        cache = root / name / cold.get("cache", "cache")
        _, shared = panel.shared_winner(cache)
        if name == "quick":
            control = shared
        else:
            if cold.get("shared_quick_control") != control["config_id"]:
                raise ValueError("missing or mismatched shared control")
            panel.check_control(control, shared)
        winners = {}
        for family in (*FIXED, *SWAPS):
            path, = (cache / "runtime_winners" / family).glob("*/*.json")
            data = json.loads(path.read_text())
            winners[family] = dict(key=str(path.relative_to(cache)), id=data["config_id"],
                                   config=data["config"])
        arms[name] = dict(winners=winners, cold=cold)
    return dict(case=case, spec=json.loads(json.dumps(asdict(spec))), env=env, arms=arms)


def prepare(root, dest, arms, mix, spec):
    # Swaps use Quick's attention key. Whole endpoints retain their own key.
    expected = {}
    endpoint = mix in ("quick", "thorough")
    sources = dict.fromkeys((*FIXED, *SWAPS), mix) if endpoint else select(arms, mix)
    for family, name in sources.items():
        entry = arms[name]["winners"][family]
        if not endpoint and entry["key"] != arms["quick"]["winners"][family]["key"]:
            raise ValueError(f"winner contexts differ on {family}")
        src = root / name / arms[name]["cold"].get("cache", "cache")
        path = Path(entry["key"])
        if path.is_absolute() or ".." in path.parts or path.parts[:2] != ("runtime_winners", family):
            raise ValueError("invalid winner path")
        out = dest / path
        out.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src / path, out)
        expected[family] = entry
    os.environ["RTX_AUTOTUNE_CACHE_DIR"] = str(dest)
    policy = panel.suite.effort(mix if endpoint else "quick")
    result, winners = panel.suite.warm(spec, dest, "mxfp8", policy)
    if any(winners[f][k] != v for f, fields in expected.items() for k, v in fields.items()):
        raise RuntimeError(f"unexpected dispatch for {mix}")
    return result, {k: w["id"] for k, w in winners.items()}


def shared_timings(root, output):
    """Compare the same two configurations under direct and outer replay."""
    from rtx.autotune.deployment_qualification import qualify_pair
    from rtx.autotune.mlp import make_mlp_adapter
    from rtx.mlp import MXFP8MLPConfig

    row = json.loads((root / "verified.json").read_text())
    if row["env"] != panel.metadata() or row["case"] != "moe512-skew":
        raise ValueError("requires the original moe512-skew environment")
    output.mkdir(parents=True, exist_ok=False)
    before = panel.observe()
    configs = [MXFP8MLPConfig.from_dict(row["arms"][arm]["winners"][SWAPS[2]]["config"])
               for arm in ("quick", "thorough")]
    if configs[0] == configs[1]:
        raise ValueError("same shared MLP configuration")
    spec = panel.panel(0)[row["case"]]
    shapes = ((spec.tokens, spec.width), (2 * spec.shared, spec.width), (spec.width, spec.shared))
    torch.manual_seed(810)
    report = dict(before=before)
    with torch.cuda.stream(torch.cuda.Stream()):
        operands = [torch.randn(size, device="cuda", dtype=torch.bfloat16) * .05 for size in shapes]
        for mode in ("outer_capture", "selected_direct"):
            adapters = {c: make_mlp_adapter(*operands, phase="train", initial=c,
                        measurement_mode=mode, _calibrated_timing=True,
                        samples=11, calls_per_sample=8) for c in configs}
            for config, adapter in adapters.items():
                trial = adapter.evaluate(config)
                if trial.status != "ok":
                    raise RuntimeError(trial.error)
            _, report[mode] = qualify_pair(
                *configs, lambda c: adapters[c].evaluate(c), rounds=6,
                remeasure=lambda c: adapters[c].evaluator(c, retry=True))
    report["after"] = panel.observe()
    panel.write(output / "surface.json", report)


def run(root, output, mixes):
    env = panel.metadata()
    if mixes == ("quick", "thorough"):
        case = "moe512-skew"
        row = endpoints(root, case, panel.panel(0)[case], env)
        raw = json.dumps(row, sort_keys=True).encode()
    else:
        raw = (root / "verified.json").read_bytes()
        row = json.loads(raw)
    case = row["case"]
    spec = panel.panel(0)[case]
    if row["env"] != env or row["spec"] != json.loads(json.dumps(asdict(spec))):
        raise ValueError("requires the original source, device, workload and software")
    for name in ("quick", "thorough"):
        if panel.cold_record(case, spec, root, name, env) != row["arms"][name]["cold"]:
            raise ValueError("cold record changed")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(case=case, env=env, record=hashlib.sha256(raw).hexdigest(),
                  families=SWAPS, arms={}, before=panel.observe())
    owners = {}
    graphs = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for mix in mixes:
            (block, x0, tables0, dy0, plan), ids = prepare(root, output / mix, row["arms"], mix, spec)
            if mix == mixes[0]:
                x, tables, dy = x0, tables0, dy0
                original = (x.detach().clone(), dy.clone())
                gen = torch.Generator(device="cuda").manual_seed(811)
                other = [torch.empty_like(v).normal_(generator=gen) for v in original]
            else:
                block.load_state_dict(owners[mixes[0]][0].state_dict())
            with torch.no_grad():
                x.copy_(original[0])
                dy.copy_(original[1])
            graph, values, step = panel.suite.capture(block, x, tables, dy, True)
            if mix == mixes[0]:
                ref = [v.clone() for v in values]
            initial = panel.suite.compare(ref, values)
            with torch.no_grad():
                x.copy_(other[0])
                dy.copy_(other[1])
            expected = step()
            graph.replay()
            if mix == mixes[0]:
                changed = [v.clone() for v in values]
            errors = [initial, panel.suite.compare(changed, values),
                      panel.suite.compare(expected, values)]
            if max(map(max, errors)) > .01:
                raise RuntimeError(f"numerical guard failed for {mix}: {errors}")
            report["arms"][mix] = dict(ids=ids, plan=plan.index, errors=errors)
            owners[mix] = block, values, step
            graphs[mix] = graph
            print(mix, ids, errors, flush=True)
        # Match the original confirmation, which times the changed inputs.
        for mix in mixes[1:]:
            timing = panel.evaluate_timing(graphs[mixes[0]], graphs[mix], 8, 4.)
            report["arms"][mix]["timing"] = timing
            print(mix, timing["ratios"], timing["speedup"], flush=True)
            panel.write(output / "results.json", report)
    report["after"] = panel.observe()
    panel.write(output / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--interactions", action="store_true")
    group.add_argument("--endpoints", action="store_true")
    group.add_argument("--shared-only", action="store_true")
    args = parser.parse_args()
    if args.shared_only:
        shared_timings(args.root.resolve(), args.output.resolve())
    else:
        choices = ("QQQ", *EXTRA) if args.interactions else INITIAL
        run(args.root.resolve(), args.output.resolve(),
            ("quick", "thorough") if args.endpoints else choices)
