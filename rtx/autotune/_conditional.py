"""Rank joint proposals within a measured execution path. No winner data."""

import hashlib
import json
from functools import lru_cache
from importlib.resources import files

from ._hierarchy import backend
from .core import Proposal

DIGEST = "21773bdb611b7f3a1fa85f74cc411060168061f0e944c87e2753e086b1eef748"


@lru_cache(maxsize=1)
def prior():
    raw = (
        files(__package__)
        .joinpath("artifacts", "ffn", "conditional_v1.json")
        .read_bytes()
    )
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("invalid conditional proposal artifact")
    return json.loads(raw)


def keys(family, path, workload, name):
    rows = workload.get("m", workload.get("tokens"))
    state = workload.get("backward_state", "recompute")
    tag = "/".join((family, *path, state))
    yield family
    yield family + ":" + name
    yield tag + ":" + name
    yield tag + ("/small:" if rows < 4096 else "/large:") + name


def estimate(table, family, path, workload, name):
    # Shrink sparse cells toward broader evidence. Separate comparisons
    # against the parent from full factorial comparisons against all subsets.
    win, loss, joint = 0.05, 0.5, 0.01
    for k in keys(family, path, workload, name):
        n, w, l, m, j = table.get(k, (0, 0, 0, 0, 0))
        win = (w + 16 * win) / (n + 16)
        loss = (l + 16 * loss) / (n + 16)
        joint = (j + 16 * joint) / (m + 16)
    return win, loss, joint


def priority(table, family, path, workload, name):
    win, loss, joint = estimate(table, family, path, workload, name)
    return win + joint - 0.1 * loss


def reverse(adapter, history, winner):
    """Give a successful group a chance to simplify, using its recorded parent."""
    from .interactions import apply_group

    if winner.strategy != "grouped_mutation" or not winner.coordinate_value:
        return
    controls = winner.metadata.get("without_axis", {})
    parent = next(
        (
            o
            for o in history.current
            if o.config_id == winner.parent_config_id and o.outcome.timing_eligible
        ),
        None,
    )
    if parent is None or parent.score < 1.015 * winner.score:
        return
    axes = winner.metadata.get("group_axes", ())
    edits = []
    for k in axes:
        # Journals decode tuples as lists. Always recover the live axis value.
        for v in adapter.axes[k]:
            if json.dumps(v, sort_keys=True) == json.dumps(
                winner.coordinate_value[k], sort_keys=True
            ):
                edits.append((k, v))
                break
        else:
            return
    for k in axes:
        expected = controls.get(k)
        if not expected or expected in history.seen_ids:
            continue
        c = apply_group(adapter, parent.config, [(a, v) for a, v in edits if a != k])
        if adapter.config_id(c) == expected and not adapter.rejection(c):
            yield Proposal(
                c,
                "grouped_mutation",
                parent_config_id=winner.config_id,
                coordinate=winner.coordinate,
                metadata={"ablated_axis": k},
            )


def rank(adapter, parent, groups, rng):
    table = prior()
    path = backend(adapter.context.family, parent.config)
    # Preserve randomized ties and one in four exploration opportunities.
    if rng.randrange(4):
        groups.sort(
            key=lambda g: priority(
                table, adapter.context.family, path, adapter.context.workload, g.name
            ),
            reverse=True,
        )
