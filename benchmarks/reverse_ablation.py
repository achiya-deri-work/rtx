"""Offline nominations and isolated on-device factorial replay of tuning winners."""

import argparse
import itertools
import json
import random
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median

ROUTE = "balanced_routing"
MOE = "mxfp8_balanced_experts"
MLP = "mxfp8_recompute_mlp"


ACCEPT_SPEEDUP = 1.015
STRONG_SPEEDUP = 1.02


def clears(complete, gains, local=(), *, threshold=ACCEPT_SPEEDUP):
    """Require both orders, all controls, and an independent factorial contrast."""
    return (
        complete
        and len(gains) >= 2
        and (not local or len(local) == len(gains))
        and all(g >= threshold for g in (*gains, *local))
    )


def leaves(obj, prefix=""):
    for key, value in obj.items():
        if isinstance(value, dict):
            yield from leaves(value, prefix + key + ".")
        else:
            yield prefix + key, value


def routing_fields(config):
    # See routing.make_routing_adapter.serialize. A transition back to a
    # default is an edit even though the field disappears from the journal.
    return {
        "flat_row_backend": "cta",
        "flat_column_shards_forward": 0,
        "flat_column_shards_backward": 0,
        **dict(leaves(config)),
    }


def propose(db):
    """Use train sessions only. Never compare raw latency across sessions."""
    from .analyze_interactions import paired_finalists

    db.row_factory = sqlite3.Row
    cases = []
    for s in db.execute("""SELECT s.*, r.spec,r.device,r.model,r.effort,r.source FROM searches s
        JOIN runs r USING(run) WHERE r.fold='train' AND r.device LIKE '5090-%'
        AND s.winner IS NOT NULL ORDER BY s.run,s.session"""):
        if s["family"] not in (ROUTE, MOE, MLP):
            continue
        trials = {
            r["config_id"]: r
            for r in db.execute(
                "SELECT * FROM trials WHERE session=? AND eligible ORDER BY seq",
                (s["session"],),
            )
        }
        win = trials.get(s["winner"])
        if win is None:
            continue
        common = {
            k: s[k]
            for k in (
                "family",
                "run",
                "device",
                "model",
                "session",
                "effort",
                "source",
                "winner",
            )
        }
        common.update({k: json.loads(s[k]) for k in ("context", "spec")})

        def nominate(method, base, edits, group, s=s, win=win, common=common):
            paired = paired_finalists(
                {
                    "confirmation": s["confirmation"],
                    "parent": base["config_id"],
                    "config_id": s["winner"],
                }
            )
            gain = base["median_ms"] / win["median_ms"]
            cases.append(
                dict(
                    **common,
                    method=method,
                    base=json.loads(base["config"]),
                    parent=base["config_id"],
                    edits=edits,
                    group=group,
                    paired=paired,
                    archive_gain=gain,
                )
            )

        # Reverse the actual adapter moves, including composite vector/geometry choices.
        if win["strategy"] == "grouped_mutation" and win["parent"] in trials:
            nominate(
                "winner",
                trials[win["parent"]],
                json.loads(win["edits"]),
                win["coordinate"],
            )
        # Recover unlabeled dependencies between nearby schedules. Restrict
        # raw leaf differences to actual routing knobs, with prerequisites first.
        if s["family"] != ROUTE:
            continue
        target = routing_fields(json.loads(win["config"]))
        for tid, t in trials.items():
            if tid == s["winner"] or t["median_ms"] < 1.01 * win["median_ms"]:
                continue
            old = routing_fields(json.loads(t["config"]))
            diff = {k: v for k, v in target.items() if old.get(k) != v}
            if not 2 <= len(diff) <= 3:
                continue
            nominate("neighbor", t, diff, "+".join(sorted(diff)))

    def rank(c):
        rounds = c["paired"]
        return (
            len(rounds) >= 2 and min(rounds) > 1.01,
            c["device"] == "5090-1",
            min(rounds) if rounds else c["archive_gain"],
        )

    buckets = defaultdict(list)
    seen = set()
    for c in sorted(cases, key=rank, reverse=True):
        identity = (c["session"], c["parent"], c["winner"])
        if identity in seen:
            continue
        seen.add(identity)
        buckets[c["method"], c["family"], len(c["edits"])].append(c)
    return [c for row in itertools.zip_longest(*buckets.values()) for c in row if c]


def expert_chains(db):
    """Mine monotone expert search paths and replay on matching train shapes.

    A recipe is one component, even if it changes several implementation
    fields. Reuse only exactly matching parent configurations for transfer.
    """
    from .analyze_interactions import paired_finalists

    db.row_factory = sqlite3.Row
    allowed = {
        "prepared.recompute.recipe",
        "movement_threads",
        "combine_reduce_engine",
        "dx_reduce_engine",
        "combine_vector_width",
    }
    paths = {}
    targets = []
    for s in db.execute("""SELECT s.*, r.spec,r.device,r.model,r.effort,r.source FROM searches s
        JOIN runs r USING(run) WHERE r.fold='train' AND r.device LIKE '5090-%'
        AND s.family='mxfp8_balanced_experts' AND s.winner IS NOT NULL ORDER BY s.run,s.session"""):
        trials = {
            t["config_id"]: t
            for t in db.execute(
                "SELECT * FROM trials WHERE session=? AND eligible ORDER BY seq",
                (s["session"],),
            )
        }
        common = {
            k: s[k]
            for k in ("family", "run", "device", "model", "session", "effort", "source")
        }
        common.update({k: json.loads(s[k]) for k in ("context", "spec")})
        targets.append((common, trials, s["winner"]))
        tip = trials.get(s["winner"])
        node = tip
        changes = {}
        touched = set()
        while node is not None and len(changes) < 3:
            axis = node["coordinate"]
            base = trials.get(node["parent"])
            if (
                axis not in allowed
                or axis in changes
                or not base
                or base["median_ms"] <= node["median_ms"]
            ):
                break
            prior = dict(leaves(json.loads(base["config"])))
            after = dict(leaves(json.loads(node["config"])))
            patch = {k: v for k, v in after.items() if prior.get(k) != v}
            if not patch or prior.keys() != after.keys() or touched.intersection(patch):
                break
            if axis == "prepared.recompute.recipe":
                if any(
                    k != "prepared.joint_recompute_engine"
                    and not k.startswith("prepared.recompute.")
                    for k in patch
                ):
                    break
            elif set(patch) != {axis}:
                break
            changes = {axis: patch, **changes}
            touched.update(patch)
            node = base
            if len(changes) < 2:
                continue
            gain = base["median_ms"] / tip["median_ms"]
            if gain <= 1.01:
                continue
            paired = paired_finalists(
                {
                    "confirmation": s["confirmation"],
                    "parent": base["config_id"],
                    "config_id": s["winner"],
                }
            )
            path = {
                **common,
                "base": json.loads(base["config"]),
                "parent": base["config_id"],
                "winner": s["winner"],
                "edits": changes,
                "group": "+".join(changes),
                "paired": paired,
                "archive_gain": gain,
                "method": "chain",
            }
            paths[s["session"], base["config_id"]] = path
    result = sorted(
        paths.values(), key=lambda c: (-len(c["edits"]), -c["archive_gain"])
    )
    # Transfer the whole chain once per new workload. No target speed filtering.
    transfers = []
    seen = {
        (p["parent"], p["winner"], json.dumps(p["context"]["workload"], sort_keys=True))
        for p in result
    }
    for path in result:
        for target, trials, local_winner in targets:
            if (
                local_winner not in trials
                or path["parent"] not in trials
                or path["winner"] in trials
                or target["source"] != path["source"]
            ):
                continue
            key = (
                path["parent"],
                path["winner"],
                json.dumps(target["context"]["workload"], sort_keys=True),
            )
            if key in seen:
                continue
            seen.add(key)
            transfers.append(
                {
                    **path,
                    **target,
                    "method": "transfer",
                    "donor": path["session"],
                    "local_winner": local_winner,
                    "anchor": json.loads(trials[local_winner]["config"]),
                    "paired": [],
                    "archive_gain": None,
                }
            )
    return result + transfers


def patch_config(a, base, edits):
    from copy import deepcopy

    value = deepcopy(a.serialize(base))
    for _, patch in edits:
        for k, v in patch.items():
            *parts, last = k.split(".")
            parent = value
            for part in parts:
                parent = parent[part]
            parent[last] = v
    return a.deserialize(value)


def fixture(c, cache, seed):
    import torch

    from rtx.autotune import mlp, moe, routing
    from rtx.autotune.preparation_runtime import _preparation_device_profile

    from . import model_autotune as suite

    torch.manual_seed(seed)
    policy = replace(suite.effort(c["effort"]), seed=seed)
    spec = suite.Model(**c["spec"])
    w = c["context"]["workload"]
    tags = c["context"]["tags"]
    block = suite.Block(
        spec, mode="off", cache=cache, backend="mxfp8", policy=policy, device="cuda"
    )
    f = block.ffn
    x = torch.randn(
        spec.tokens, spec.width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    device = _preparation_device_profile(x.device)
    if c["family"] == ROUTE:
        scores = f.router.log_affinities(x)
        ev = routing.RoutingEvaluator(scores, tags, "train", policy)
        a = routing.make_routing_adapter(
            *scores.shape,
            w["k"],
            ev.evaluate,
            initial=routing.RoutingKernelConfig.from_dict(tags["initial"]),
            device=device,
            tags=tags,
            **{
                k: w[k]
                for k in ("sinkhorn_iterations", "dual_iterations", "repair_rounds")
            },
        )
    elif c["family"] == MOE:
        shape = tuple(
            w[k]
            for k in ("tokens", "d_model", "experts", "capacity", "top_k", "hidden")
        )
        init, _ = moe.legal_tuning_initial(
            shape, moe.MXFP8MoEConfig.from_dict(tags["initial"]), "train"
        )
        operands = (x, f.gate_up.weight, f.down.weight, *f.router(x))
        ev = moe.MoEEvaluator(
            operands, "train", policy, gate_up_state=init.gate_up_state
        )
        a = moe.make_moe_adapter(
            shape, ev.evaluate, initial=init, device=device, tags=tags
        )
    elif c["family"] == MLP:

        def weight(m, n):
            return torch.empty((m, n), device="cuda", dtype=torch.bfloat16).normal_(
                std=0.02
            )

        a = mlp.make_mlp_adapter(
            x,
            weight(2 * w["h"], w["k"]),
            weight(w["o"], w["h"]),
            backward_state=w.get("backward_state", "recompute"),
            precision=w["precision"],
            activation=w["activation"],
            **{
                k: tags[k]
                for k in ("measurement_mode", "warmup", "samples", "calls_per_sample")
            },
        )
    if a.context.workload != w:
        raise ValueError("workload mismatch")
    return a


def cube(a, c):
    from rtx.autotune.interactions import apply_group, mutation_groups

    base = a.deserialize(c["base"])
    if a.config_id(base) != c["parent"]:
        raise ValueError("parent mismatch")
    axes = list(c["edits"])
    if len(axes) not in (2, 3):
        raise ValueError("expected a pair or triple")
    if c["method"] == "winner":
        axes = next(g.axes for g in mutation_groups(a) if g.name == c["group"])
    else:
        # warp_cached is normalized away until shards fit the register cache.
        # CTA row counts, conversely, must be assigned after switching to CTA.
        first = {
            "segmented_quotas",
            "metadata_backend",
            "flat_row_backend",
            "qb_backend",
        }
        if c["edits"].get("flat_row_backend") == "warp_cached":
            first.remove("flat_row_backend")
            axes.sort(key=lambda k: k == "flat_row_backend")
        axes.sort(key=lambda k: k not in first)

    chained = c["method"] in ("chain", "transfer")

    def resolve(k):
        if chained:
            return c["edits"][k]
        for v in a.axes.get(k, ()):
            if json.loads(json.dumps(v)) == c["edits"][k]:
                return v
        raise ValueError(f"unknown coordinate value for {k}")

    edits = [(k, resolve(k)) for k in axes]

    apply = patch_config if chained else apply_group

    def build(edits):
        return [
            apply(a, base, [e for i, e in enumerate(edits) if mask & (1 << i)])
            for mask in range(1 << len(edits))
        ]

    arms = build(edits)
    if a.config_id(arms[-1]) != c["winner"]:
        raise ValueError("winner mismatch")
    for i in reversed(range(len(edits))):
        if a.config_id(arms[-1 - (1 << i)]) == c["winner"]:
            edits.pop(i)
            arms = build(edits)
    if len(edits) < 2:
        raise ValueError("only one effective change")
    # A collapsed conditional axis is a real competitor only once.
    ids = [a.config_id(x) if a.rejection(x) is None else None for x in arms]
    if None in (ids[0], ids[-1]) or ids[-1] in ids[:-1]:
        raise ValueError("invalid endpoints or reducible winner")
    configs = {cid: x for cid, x in zip(ids, arms, strict=True) if cid is not None}
    extra = {}
    if "anchor" in c:
        anchor = a.deserialize(c["anchor"])
        if a.config_id(anchor) != c["local_winner"] or a.rejection(anchor):
            raise ValueError("invalid local winner")
        extra["local_winner"] = c["local_winner"]
        configs[c["local_winner"]] = anchor
    if set(dict(edits)) == {"metadata_backend", "metadata_threads"}:
        for t in a.axes["metadata_threads"]:
            alt = a.update_fn(arms[-1], "metadata_threads", t)
            if not a.rejection(alt):
                extra[str(t)] = a.config_id(alt)
                configs[a.config_id(alt)] = alt
    return {
        "edits": edits,
        "ids": ids,
        "extra": extra,
        "configs": {k: a.serialize(v) for k, v in configs.items()},
    }, configs


def score(plan, passes):
    ids = plan["ids"]
    full = ids[-1]
    controls = set(ids[:-1]) - {None}
    complete = None not in ids and len(set(ids)) == len(ids)
    gains = [min(t[k] for k in controls) / t[full] for t in passes]
    anchor = plan.get("extra", {}).get("local_winner")
    local = [t[anchor] / t[full] for t in passes] if anchor else []
    times = {k: median(t[k] for t in passes) for k in passes[0]}
    gain = min(times[k] for k in controls) / times[full]
    return {
        "complete": complete,
        "gain": gain,
        "passes": gains,
        "parent": times[ids[0]] / times[full],
        "best_control": ids.index(min(controls, key=times.get)),
        "ms": times,
        "interaction_ms": sum(
            (-1) ** ((len(ids) - 1) ^ i).bit_count() * times[k]
            for i, k in enumerate(ids)
        )
        if complete
        else None,
        "passed": clears(complete, gains, local),
        "strong": clears(complete, gains, local, threshold=STRONG_SPEEDUP),
    }


def measure(c, root, seed):
    import torch

    from rtx.autotune.outcomes import raise_if_fatal_device_context_error

    from . import tuning_regression as panel

    env = panel.metadata()
    if env["source"] != c["source"] or "5090" not in env["gpu"]:
        raise RuntimeError("source or device mismatch")
    report = {"seed": seed, "env": env, "before": panel.observe(), "records": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        a = fixture(c, root / "cache", seed)
        plan, configs = cube(a, c)
        report["plan"] = plan
        order = list(configs)
        random.Random(seed).shuffle(order)
        passes = []
        for seq in (order, order[::-1]):
            times = {}
            for cid in seq:
                start = time.monotonic()
                out = a.evaluate(configs[cid])
                raise_if_fatal_device_context_error(out.error)
                report["records"].append(
                    {
                        "cid": cid,
                        "seconds": time.monotonic() - start,
                        "eligible": out.timing_eligible,
                        "outcome": out.as_dict(),
                    }
                )
                if not out.successful:
                    report["invalid"] = out.status
                    return report
                if out.timing_eligible:
                    times[cid] = out.median_ms
            passes.append(times)
        report["after"] = panel.observe()
        if all(len(t) == len(configs) for t in passes):
            report["score"] = score(plan, passes)
        else:
            report["invalid"] = "unstable"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--index", type=int)
    p.add_argument("--seed", type=int, default=19381)
    p.add_argument(
        "--chains",
        action="store_true",
        help="Use monotone expert paths and transfers for the manifest",
    )
    args = p.parse_args()
    root = args.root.resolve()
    manifest = root / "cases.json"
    if args.index is None:
        db = sqlite3.connect((root / "source.sqlite").as_uri() + "?mode=ro", uri=True)
        cases = expert_chains(db) if args.chains else propose(db)
        with manifest.open("x") as f:
            json.dump(cases, f)
        print(Counter((c["method"], c["family"], len(c["edits"])) for c in cases))
        return
    from . import tuning_regression as panel

    c = json.loads(manifest.read_text())[args.index]
    print(args.index, c["run"], c["method"], c["group"], time.ctime(), flush=True)
    result = measure(c, root, args.seed)
    panel.write(root / f"case-{args.index:03d}-{args.seed}.json", result)
    print(result.get("score", result.get("invalid")), flush=True)


if __name__ == "__main__":
    main()
