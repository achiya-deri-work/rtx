"""Separate local schedules from work passed between projection phases."""

from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

from .first_hit import FirstHitPolicy
from .orchestrator import NoEligibleTimingError


def budgets(limit, prepack, forward_count):
    """Spend the quick budget on both pipelines before adding more tiles."""
    policies = [bool(prepack)]
    if prepack is None and limit >= 4:
        policies.append(True)
    for i, saved in enumerate(policies):
        cap = (limit + len(policies) - i - 1) // len(policies)
        forward = min(forward_count, max(1, cap // 2))
        yield saved, forward, cap - forward


def matched_control(base, candidate):
    """Remove the saved columns while keeping every backward knob identical."""
    return replace(candidate, prepack=False, fwd=base.fwd)


def accept_columns(
    *, baseline, matched, packed, backward, matched_backward, added_forward
):
    """All times in ms. Independent gradient schedule gains do not count."""
    return packed < min(baseline, matched) and matched_backward - backward > max(
        0, added_forward
    )


def tune_phases(
    search, *, output_dir, prepack, max_trials, seconds, forward_count, fixed_fwd
):
    """The saved column layout is the only cross-phase choice for Direct."""
    FirstHitPolicy(max_trials=max_trials, seconds=seconds)
    started = monotonic()
    trials = checks = 0
    evidence = {}
    winner = None

    def remaining():
        return seconds - (monotonic() - started)

    def run(phase, saved, count, *, fwd=None, check=None):
        nonlocal trials, checks
        result = search(
            phase,
            saved,
            count,
            max(1e-6, remaining()),
            output_dir if check is None else Path(output_dir) / "qualification",
            fwd,
            check,
        )
        if check is None:
            trials += result.evaluated_trials
        else:
            checks += result.evaluated_trials
        return result

    try:
        for saved, nf, nb in budgets(max_trials, prepack, forward_count):
            if winner is not None and remaining() <= 0:
                break
            if fixed_fwd is None:
                f = run("forward", saved, nf)
                if remaining() <= 0 or not nb:
                    # Never promote a new save policy on a partial measurement.
                    if winner is None:
                        winner = f
                        evidence["timed"] = "forward"
                    break
                tile = f.config.fwd
            else:
                nb += nf
                tile = fixed_fwd
            b = run("backward", saved, nb, fwd=tile)
            if remaining() <= 0:
                if winner is None:
                    winner = b
                    evidence["timed"] = "backward"
                break
            plan = b.config
            total = run("training", saved, 1, check=plan)
            evidence["columns" if saved else "bf16"] = {
                "plan": asdict(plan),
                "backward": b.median_ms,
                "joint": total.median_ms,
                "forward": f.median_ms if fixed_fwd is None else None,
            }
            if winner is None:
                winner = total
                continue
            if remaining() <= 0 or total.median_ms >= winner.median_ms:
                break
            # Replaying the same dX, dW and launch order under the original save
            # policy charges only the work moved across the autograd boundary.
            control = matched_control(winner.config, plan)
            if control == winner.config:
                other = winner.median_ms
                other_b = evidence["bf16"]["backward"]
            else:
                other_b = run("backward", False, 1, check=control).median_ms
                if remaining() <= 0:
                    break
                measured = run("training", False, 1, check=control)
                other = measured.median_ms
                if other < winner.median_ms and other_b < evidence["bf16"]["backward"]:
                    # If the challenger only discovered a better dX/dW plan,
                    # use those kernels with the original fast forward.
                    winner = measured
            evidence["matched"] = {
                "plan": asdict(control),
                "backward": other_b,
                "joint": other,
            }
            if accept_columns(
                baseline=winner.median_ms,
                matched=other,
                packed=total.median_ms,
                backward=b.median_ms,
                matched_backward=other_b,
                added_forward=f.median_ms - evidence["bf16"]["forward"],
            ):
                winner = total

    except NoEligibleTimingError:
        if winner is None:
            raise
        # An unstable challenger must not discard a qualified incumbent.
        evidence["incomplete_challenger"] = True

    evidence["qualification_trials"] = checks
    return replace(
        winner,
        evaluated_trials=trials,
        elapsed_s=monotonic() - started,
        strategy_trials={"first_hit": trials},
        tuning_evidence=evidence,
    )
