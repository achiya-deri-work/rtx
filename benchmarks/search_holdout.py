"""Paired cold searches on unseen model architectures. Run each arm in a fresh process."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

from .search_learning import EXPERT, MLP, ROUTE, load, write
from .search_ranker import encoded, features, predict

# Alternate the first arm. One component per held-out architecture.
TAIL = {50: "thorough", 39: "thorough", 24: "extensive"}
PANEL = {15: EXPERT, 63: EXPERT, 60: MLP, 8: MLP, 23: ROUTE, 79: ROUTE, 20: MLP}


def cases(root):
    sessions = load(root)
    train = [s for s in sessions if s["fold"] == "train"]
    seen = set()
    for s in sessions:
        if (
            s["fold"] == "test"
            and s["effort"] == "thorough"
            and PANEL.get(s["model"]) == s["family"]
        ):
            if any(
                t["family"] == s["family"]
                and t["context"]["workload"] == s["context"]["workload"]
                for t in train
            ):
                raise ValueError("holdout workload appears in training")
            if s["model"] in seen:
                raise ValueError("duplicate holdout")
            seen.add(s["model"])
            # Outcomes, selected configurations and incumbent scores never reach either arm.
            write(
                root / f"m{s['model']}.json",
                {k: s[k] for k in ("family", "effort", "model", "context", "spec")},
            )

    if seen != set(PANEL):
        raise ValueError("incomplete holdout")


class Scorer:
    def __init__(self, adapter, root):
        self.adapter = adapter
        self.context = adapter.context.as_dict()
        self.rank = json.loads((root / "rank_model.json").read_text())[
            adapter.context.family
        ]
        self.mutation = json.loads((root / "mutation_model.json").read_text())
        self.scores = {}
        self.cost = 0.0
        self.calls = 0

    def score(self, c, parent=None):
        t = time.monotonic()
        a = self.adapter
        key = (a.config_id(c), a.config_id(parent) if parent is not None else None)
        if key not in self.scores:
            config = a.serialize(c)
            q = predict(self.rank, encoded(features(self.context, config)))
            if parent is not None:
                p = predict(
                    self.mutation,
                    encoded(features(self.context, config, a.serialize(parent))),
                )
                q += 0.15 * p
            self.scores[key] = q
        self.cost += time.monotonic() - t
        self.calls += 1
        return self.scores[key]


class Guided:
    """Rerank legal proposals from one arm, preserving the existing bandit."""

    def __init__(self, inner, scorer):
        self.inner, self.scorer = inner, scorer

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def propose(self, adapter, history, rng, limit):
        options = self.inner.propose(adapter, history, rng, max(limit, 6))
        parents = {o.config_id: o.config for o in history.successful}

        def score(p):
            return self.scorer.score(p.config, parents.get(p.parent_config_id))

        return sorted(options, key=score, reverse=True)[:limit]


def guide(tuner, root, *, route_guard=False):
    scorer = Scorer(tuner.adapter, root)
    # Keep the mandatory seed and the same coverage set. No candidates are injected.
    coverage = tuner.coverage_proposals
    keep = 0
    if route_guard:
        from .search_ranker import protected_prefix

        a = tuner.adapter
        if a.context.family != ROUTE:
            raise ValueError("reliability guard requires a routing adapter")
        model = json.loads((root / "reliability_model.json").read_text())
        probes = [a.initial_config, *(p.config for p in coverage[:2])]
        keep = (
            protected_prefix(
                [
                    predict(model, encoded(features(scorer.context, a.serialize(c))))
                    for c in probes
                ]
            )
            - 1
        )
    scorer.protected = keep
    tuner.coverage_proposals = (
        *coverage[:keep],
        *sorted(coverage[keep:], key=lambda p: scorer.score(p.config), reverse=True),
    )
    tuner.strategies = {
        name: Guided(arm, scorer) for name, arm in tuner.strategies.items()
    }
    return scorer


def best_before(rows, deadline):
    return min(
        (r for r in rows if r["at"] <= deadline and r["eligible"]),
        key=lambda r: r["ms"],
        default=None,
    )


def adapter_for(case, out, seed):
    from rtx.autotune.runtime_coordinates import runtime_schedule_adapter

    from .reverse_ablation import fixture

    a = fixture(case, out, seed)
    if case["family"] == MLP:
        a = runtime_schedule_adapter(a)
        if "dense_structural_proposals" in case["context"]["tags"]:
            a = replace(
                a,
                context=replace(
                    a.context,
                    tags={
                        **a.context.tags,
                        "dense_structural_proposals": case["context"]["tags"][
                            "dense_structural_proposals"
                        ],
                    },
                ),
            )
    return a


def search(case, args, root, out):
    import torch

    from rtx.autotune import compile_ahead, mlp, moe, routing
    from rtx.autotune.orchestrator import NoEligibleTimingError
    from rtx.autotune.store import InMemoryTuningStore

    from .model_autotune import effort
    from .tuning_regression import metadata, observe

    env = metadata()
    before = observe()
    env["board_hash"] = hashlib.sha256(env.pop("uuid").encode()).hexdigest()

    problems = []

    class Store(InMemoryTuningStore):
        def record_event(self, session_id, kind, payload):
            if kind == "strategy_error":
                problems.append(payload)
            return super().record_event(session_id, kind, payload)

        def record_observation(self, o):
            super().record_observation(o)
            times.append(time.monotonic() - start)

    store = Store()
    times = []
    seed = 19381
    policy = replace(
        effort("balanced"),
        seed=seed,
        max_seconds=args.seconds,
        max_trials=getattr(args, "trial_cap", 16),
    )
    if args.fixed_trials:
        policy = replace(policy, max_trials=args.fixed_trials)
    a = adapter_for({**case, "effort": "balanced"}, out / "cache", seed)
    torch.cuda.synchronize()
    winner = scorer = acquisition = None
    family = case["family"]
    from rtx.kernels import _expert_cache
    owner_before = _expert_cache._stats.copy()
    start = time.monotonic()
    trace = getattr(args, "trace", False) or args.arm == "acquisition"
    preview = getattr(args, "preview", "off")
    advisor = None
    if preview == "learned":
        predictor = Scorer(a, root)
        reference = predictor.score(a.initial_config)

        def advisor(context, config):
            return max(0., .1 + predictor.score(config, a.initial_config) - reference)

    with compile_ahead(workers=getattr(args, "workers", 6), depth=getattr(args, "depth", 3),
                       speculate=preview != "off", advisor=advisor) as pool:
        if trace:
            pool.trace = []
        if family == MLP:
            if pool.speculate:
                pool.prefetch(a.context, a.initial_config)
            seeds = mlp.mlp_structural_seeds(a, "mxfp8", "train")
            tuner = mlp.make_mlp_tuner(a, store, policy, candidates=seeds)
        elif family == EXPERT:
            tuner = moe.make_moe_tuner(a, store, policy)
        else:
            tuner = routing.make_flat_effort_autotuner(a, store, policy)
        tuner.started_at = start
        if args.fixed_trials:
            # Remove early admission stops only. The ordinary wall limit and
            # mandatory confirmation policy remain as independent safeguards.
            tuner.adaptive_admission = False
        quality_plan = None
        if args.arm == "quality":
            from .quality_search import install as install_quality
            quality_plan = install_quality(tuner, root)
        if args.arm == "acquisition":
            from .search_acquisition import install

            acquisition = install(tuner, root, pool, transfer=args.transfer)
            if args.fixed_trials:
                tuner.admission_reason = None
        if args.arm == "learned":
            scorer = guide(tuner, root, route_guard=args.route_guard)
        direct = family == MLP and getattr(args, "direct_screens", False)
        if direct and not tuner.finalist_rounds:
            raise ValueError("direct screens require paired Inductor confirmation")
        token = mlp._direct_screens.set(direct)
        try:
            winner = tuner.tune()
        except NoEligibleTimingError:
            pass
        finally:
            mlp._direct_screens.reset(token)
        returned = time.monotonic() - start
    elapsed = time.monotonic() - start
    after = observe()
    records = [
        {
            "cid": o.config_id,
            "ms": o.outcome.median_ms,
            "eligible": o.outcome.timing_eligible,
            "screen_only": o.outcome.metadata.get("screen_only", False),
            "direct_screen": o.outcome.metadata.get("direct_screen", False),
            "timing": {k: o.outcome.metadata[k] for k in (
                "sampling", "screen", "graph_warmup", "actual_calls_per_sample",
                "rejected_batches", "captured_steps_per_replay", "queued",
            ) if k in o.outcome.metadata},
            "timings_ms": o.outcome.timings_ms,
            "strategy": o.strategy,
            "status": o.outcome.status,
            "at": t,
            "config": a.serialize(o.config),
            "wait_s": o.metadata.get("compile_ahead_wait_s", 0),
            "elapsed_s": o.elapsed_s,
            "compile_ms": o.outcome.compile_ms,
            "parent": o.parent_config_id,
            "coordinate": o.coordinate,
            "rule": o.metadata.get("rule"),
            "transfer": o.metadata.get("transfer"),
            "probe": o.metadata.get("probe"),
            "max_error": o.outcome.max_abs_error,
        }
        for t, o in zip(times, store.observations, strict=True)
    ]
    selected = None if winner is None else a.config_id(winner.config)
    best = best_before(records, args.seconds)
    result = {
        "model": case["model"],
        "arm": args.arm,
        "family": family,
        "seed": seed,
        "env": env,
        "seconds": args.seconds,
        "fixed_trials": args.fixed_trials,
        "returned": returned,
        "wall_s": elapsed,
        "stats": pool.stats,
        "preview": preview,
        "auto_workers": pool.auto,
        "owner_cache": dict(_expert_cache._stats - owner_before),
        "preview_model_s": predictor.cost if advisor else 0.,
        "errors": pool.errors,
        "rank_s": scorer.cost if scorer else 0,
        "scored": len(scorer.scores) if scorer else 0,
        "protected": scorer.protected if scorer else None,
        "route_guard": bool(scorer and args.route_guard),
        "records": records,
        "promoted": selected,
        "deadline_best": best["cid"] if best else None,
        "model_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.glob("*_model.json")
        },
    }
    if trace:
        result.update(
            before=before,
            after=after,
            prepares=pool.trace,
            jobs=list(pool.jobs_log.values()),
            strategy_errors=problems,
            workers=pool.worker_count,
            depth=pool.depth,
            context=a.context.as_dict(),
        )
    if quality_plan is not None:
        result["quality_plan"] = quality_plan
    if acquisition:
        result.update(
            decisions=acquisition.log,
            dense_audit=acquisition.portfolio.audit if acquisition.portfolio else [],
            advisor_s=acquisition.overhead,
            advisor_stop=acquisition.stop if not args.fixed_trials else None,
            applicable=len(acquisition.rules),
        )
    write(out / "result.json", result)
    print(
        case["model"],
        args.arm,
        round(elapsed, 3),
        len(records),
        result["deadline_best"],
        selected,
        pool.errors,
    )


def replay_summary(groups):
    from statistics import median

    ratios = []
    for group in groups:
        if not all(r["eligible"] for r in group):
            return {"result": "unstable"}
        a, b = (median(r["ms"] for r in group if r["arm"] == arm) for arm in "AB")
        ratios.append(a / b)
    gain = median(ratios)
    decision = "inconclusive"
    if gain >= 1.015 and min(ratios) > 1:
        decision = "learned"
    elif gain <= 1 / 1.015 and max(ratios) < 1:
        decision = "current"
    return {"result": decision, "gain": gain, "ratios": ratios}


def check_trial_match(runs):
    n = runs[0].get("fixed_trials")
    if any(r.get("fixed_trials") != n for r in runs):
        raise ValueError("different trial limits")
    if n and any(
        len(r["records"]) != n or any(t["at"] > r["seconds"] for t in r["records"])
        for r in runs
    ):
        raise ValueError("incomplete fixed-trial pair")


def compare(case, args, root, out):
    runs = [
        json.loads((root / f"m{args.model}-{arm}" / "result.json").read_text())
        for arm in ("current", args.challenger)
    ]
    for key in ("seed", "model", "family", "seconds", "env", "model_hashes"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"paired arms differ in {key}")
    check_trial_match(runs)
    picks = [best_before(r["records"], r["seconds"]) for r in runs]
    if args.arm == "promoted":
        picks = [
            next(
                (
                    t
                    for t in r["records"]
                    if t["cid"] == r["promoted"]
                    and t["eligible"]
                    and t["at"] <= r["seconds"]
                ),
                None,
            )
            for r in runs
        ]
    replay(case, picks, runs[0]["seed"], out)


def replay(case, picks, seed, out):
    groups = []
    if None in picks:
        summary = {"result": "missed_deadline"}
    elif picks[0]["cid"] == picks[1]["cid"]:
        summary = {"result": "identical", "gain": 1.0}
    else:
        from .tuning_regression import observe

        observe()
        a = adapter_for({**case, "effort": "balanced"}, out / "cache", seed)
        configs = {}
        for arm, pick in zip("AB", picks, strict=True):
            c = a.deserialize(pick["config"])
            if a.config_id(c) != pick["cid"] or a.rejection(c):
                raise ValueError(f"invalid replay of {arm}")
            configs[arm] = c
            if not a.evaluate(c).successful:
                raise ValueError(f"failed warmup of {arm}")
        for order in ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"):
            if groups:
                time.sleep(4)
            group = []
            for arm in order:
                o = a.evaluate(configs[arm])
                group.append(
                    {
                        "arm": arm,
                        "eligible": o.timing_eligible,
                        "ms": o.median_ms,
                        "status": o.status,
                        "max_error": o.max_abs_error,
                    }
                )
            groups.append(group)
            observe()
        summary = replay_summary(groups)
        if case["model"] in TAIL:
            summary["result"] = {"current": "prefix", "learned": "deep"}.get(
                summary["result"], summary["result"]
            )
    write(
        out / "result.json",
        dict(
            model=case["model"],
            picks=[p["cid"] if p else None for p in picks],
            groups=groups,
            **summary,
        ),
    )
    print(case["model"], summary)


def tail_probe(root, model, out):
    # Deliberately selected after inspecting the coverage tails, outside the holdout panel.
    (session,) = [
        s
        for s in load(root)
        if s["family"] == MLP and s["model"] == model and s["effort"] == TAIL[model]
    ]
    picks = []
    for rows in (session["rows"][:4], session["rows"]):
        row = min((r for r in rows if r["eligible"]), key=lambda r: r["median_ms"])
        picks.append({"cid": row["config_id"], "config": row["config"]})
    replay(session, picks, 19381, out)


def panel_report(root, models):
    rows = []
    for model in models:
        path = root / f"m{model}-compare" / "result.json"
        replay = json.loads(path.read_text())
        entry = {"model": model, "replay": replay}
        for arm in ("current", "learned"):
            run = json.loads((root / f"m{model}-{arm}" / "result.json").read_text())
            if run["arm"] != arm or run["model"] != model:
                raise ValueError("mismatched result")
            for r in run["records"]:
                r.pop("config")
            entry[arm] = run
        rows.append(entry)
    write(root / "holdout.json", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "arm",
        choices=[
            "cases",
            "current",
            "learned",
            "acquisition",
            "compare",
            "promoted",
            "report",
            "tail",
        ],
    )
    p.add_argument("--model", type=int, choices={**PANEL, **TAIL})
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument(
        "--fixed-trials",
        type=int,
        help="disable early admission and require this many completed trials in each arm",
    )
    p.add_argument(
        "--route-guard",
        action="store_true",
        help="preserve the first two routing controls under predicted timing instability",
    )
    p.add_argument(
        "--challenger", choices=("learned", "acquisition"), default="learned"
    )
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--workers", type=lambda v: v if v == "auto" else int(v), default=6)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--direct-screens", action="store_true")
    p.add_argument("--preview", choices=("off", "basic", "learned"), default="off")
    args = p.parse_args()
    if args.fixed_trials is not None and args.fixed_trials < 1:
        p.error("fixed trial count must be positive")
    root = args.root.resolve()
    if args.arm == "cases":
        cases(root)
        return
    if args.arm == "report":
        panel_report(root, [args.model] if args.model is not None else PANEL)
        return
    if args.model is None:
        p.error("--model is required")
    if args.arm == "tail":
        if args.model not in TAIL:
            p.error("expected a tail model")
    else:
        if args.model not in PANEL:
            p.error("expected a panel model")
        case = json.loads((root / f"m{args.model}.json").read_text())
    out = root / f"m{args.model}-{args.arm}"
    out.mkdir(exist_ok=False)
    os.environ.pop("RTX_EXPERT_CUTE_CACHE_DIR", None)
    for key, directory in [
        ("RTX_CUTE_OBJECT_CACHE_DIR", "objects"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("CUDA_CACHE_PATH", "cuda"),
    ]:
        os.environ[key] = str(out / directory)
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        if args.arm == "tail":
            tail_probe(root, args.model, out)
        elif args.arm in ("compare", "promoted"):
            compare(case, args, root, out)
        else:
            search(case, args, root, out)


if __name__ == "__main__":
    main()
