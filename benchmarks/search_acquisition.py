"""Opt-in, in-memory search policy for the second cohort. No prior wins by fiat."""

import json
import math
import time
from statistics import median

from .search_cost import footprint
from .search_learning import MLP, ROUTE
from .search_ranker import encoded, features, predict
from .search_rules import applicable, propose


def expected_gain(delta, sigma):
    """Positive part of a normal utility delta, including exploration value."""
    z = delta / sigma
    return max(
        0.0,
        delta * 0.5 * math.erfc(-z / math.sqrt(2))
        + sigma * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi),
    )


class Acquisition:
    def __init__(self, tuner, root, pool, transfer):
        self.a = tuner.adapter
        self.portfolio = None
        if self.a.context.family == MLP and self.a.context.workload["phase"] == "train":
            from .dense_portfolio import CoverageScheduler, DensePortfolio

            self.portfolio = DensePortfolio()
            tuner.scheduler = CoverageScheduler(tuner.scheduler, self.portfolio)
        self.ctx = self.a.context.as_dict()
        self.pool = pool
        self.started = tuner.started_at
        self.seconds = tuner.budget.time_budget_s - tuner.finalist_reserve_s

        def read(name):
            return json.loads((root / name).read_text())

        self.rank = read("rank_model.json")[self.a.context.family]
        self.cost = read("cost_model.json")
        self.reliability = (
            read("reliability_model.json") if self.a.context.family == ROUTE else None
        )
        self.mutation = read("mutation_model.json")
        self.rules = applicable(self.a.context, read("rules.json"), transfer=transfer)
        self.log = []
        self.cache = {}
        self.low = 0
        self.stop = None
        self.overhead = 0.0
        self.used_rules = set()
        self.seen_jobs = set()
        self.last = 0

    def utility(self, c):
        cid = self.a.config_id(c)
        if cid not in self.cache:
            x = encoded(features(self.ctx, self.a.serialize(c)))
            self.cache[cid] = (
                predict(self.rank, x),
                predict(self.reliability, x) if self.reliability else 1.0,
            )
        return self.cache[cid]

    def estimate(self, c):
        required, x = footprint(self.a.context, c, self.seen_jobs)
        base = math.exp(predict(self.cost, x))
        pool = self.pool
        fresh = required - pool.pending.keys()
        in_flight = [j for j in required - fresh if not pool.pending[j].done()]
        backlog = sum(not f.done() for f in pool.pending.values())
        measured = [
            v["end"] - v["start"]
            for v in pool.jobs_log.values()
            if "end" in v and not v.get("failed") and v["counts"].get("builds")
        ]
        job_time = median(measured) if measured else 0.3
        # Estimate remaining CPU waves, including jobs ahead in the export queue.
        waves = (
            math.ceil((len(fresh) + backlog) / pool.worker_count)
            if fresh
            else (0.5 if in_flight else 0)
        )
        wait = waves * job_time
        warm = dict(x)
        for k in x:
            if k == "new" or k.startswith("new."):
                warm[k] = 0.0
        warm["reuse"] = warm["required"]
        floor = math.exp(predict(self.cost, warm))
        # The serial estimate includes uncaptured work such as graph setup.
        seconds = max(0.001, floor + wait + 0.25 * max(0.0, base - floor - wait))
        return {
            "seconds": seconds,
            "serial": base,
            "wait": wait,
            "required": len(required),
            "fresh": len(fresh),
            "inflight": len(in_flight),
            "backlog": backlog,
            "reused": int(x["reuse"]),
        }

    def choose(self, name, options, history, rng):
        start = time.monotonic()
        best = history.best
        if best is None:
            return options[:1]
        rows = history.current
        for o in rows[self.last :]:
            self.seen_jobs.update(footprint(self.a.context, o.config, set())[0])
        self.last = len(rows)
        parents = sorted(
            (o for o in rows if o.outcome.timing_eligible), key=lambda o: o.score
        )
        by_id = {o.config_id: o for o in parents}
        extra = []
        if name == "grouped_mutation":
            extra = propose(self.a, parents[:4], self.rules, history.seen_ids)
            if self.portfolio is not None:
                extra = self.portfolio.propose(self.a, parents, history, rng)
        seen = set(history.seen_ids)
        scores = []
        incumbent = self.utility(best.config)[0]
        for p in [*extra, *options]:
            cid = self.a.config_id(p.config)
            if cid in seen or self.a.rejection(p.config):
                continue
            seen.add(cid)
            u, ok = self.utility(p.config)
            parent = by_id.get(p.parent_config_id)
            prob = 0.0
            if parent:
                prob = predict(
                    self.mutation,
                    encoded(
                        features(
                            self.ctx,
                            self.a.serialize(p.config),
                            self.a.serialize(parent.config),
                        )
                    ),
                )
            info = self.estimate(p.config)
            rule = p.metadata.get("rule")
            bonus = (
                0.025 if rule and p.metadata["multi_shape"] else 0.009 if rule else 0.0
            )
            if p.metadata.get("transfer"):
                bonus *= 0.5
            # Rank labels already include rejected trials at zero. Reliability
            # discounts exploration and prior bonuses only, not utility twice.
            delta = u - incumbent
            sigma = 0.035 if info["fresh"] else 0.02
            gain = max(delta, 0) + ok * (
                expected_gain(delta, sigma) - max(delta, 0) + 0.05 * prob + bonus
            )
            info.update(
                cid=cid,
                utility=u,
                eligible=ok,
                p_success=prob,
                expected=gain,
                priority=gain / info["seconds"],
                rule=rule,
                probe=p.metadata.get("probe"),
                coordinate=p.coordinate,
            )
            scores.append((p, info))
        if not scores:
            return []
        scores.sort(key=lambda t: -t[1]["priority"])
        selected, info = scores[0]
        # The first grouped opportunity tests the most supported applicable
        # transition. Retain a later opportunity for out-of-distribution moves.
        if name == "grouped_mutation":
            novel = [
                t
                for t in scores
                if t[1]["rule"] and t[1]["rule"] not in self.used_rules
            ]
            if novel:
                selected, info = max(
                    novel,
                    key=lambda t: (t[0].metadata["multi_shape"], t[1]["priority"]),
                )
                self.used_rules.add(info["rule"])
            elif any(t[1]["probe"] for t in scores):
                selected, info = next(t for t in scores if t[1]["probe"])
        remaining = self.seconds - (time.monotonic() - self.started)
        peak = max(t[1]["priority"] for t in scores)
        self.low = self.low + 1 if peak < 0.006 else 0
        if len(parents) >= 4 and len(rows) >= 8 and info["seconds"] > remaining:
            affordable = [t for t in scores if t[1]["seconds"] <= remaining]
            if affordable:
                selected, info = affordable[0]
            else:
                self.stop = "forecast_exceeds_budget"
        if (
            not info["probe"]
            and len(rows) >= 12
            and self.low >= 3
            and len(parents) >= 6
        ):
            earlier = [o.score for o in rows[:-5] if o.outcome.timing_eligible]
            if earlier and min(earlier) <= best.score * 1.015:
                self.stop = "low_expected_gain"
        self.log.append(
            {
                "trial": len(rows),
                "arm": name,
                "chosen": info["cid"],
                "stop": self.stop,
                "remaining": remaining,
                "options": [t[1] for t in scores],
            }
        )
        self.overhead += time.monotonic() - start
        return [selected]


class GuidedArm:
    def __init__(self, name, inner, policy):
        self.name, self.inner, self.policy = name, inner, policy

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def propose(self, adapter, history, rng, limit):
        options = self.inner.propose(adapter, history, rng, max(limit, 6))
        return self.policy.choose(self.name, options, history, rng)


def install(tuner, root, pool, *, transfer):
    policy = Acquisition(tuner, root, pool, transfer)
    tuner.strategies = {k: GuidedArm(k, v, policy) for k, v in tuner.strategies.items()}
    tuner.admission_reason = lambda: policy.stop
    return policy
