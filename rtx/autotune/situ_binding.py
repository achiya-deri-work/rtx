"""Graph-local selection for the prepared E32 SiTU layer."""

from .situ_prepared import select


def bind_situ_prepared(workload, cached, graphs, *, measure, reset):
    """Check the cache choice on the actual resident graphs and keep the winner.

    Supply independent scratch states. The caller owns RNG isolation and must
    verify matching updates before returning timings. Reset must restore each
    graph to the initial training boundary, including after a failed trial.
    Never persist this override across allocations.
    """
    plans = workload.candidates()
    if workload.experts != 32 or cached not in plans or set(graphs) != set(plans):
        raise ValueError("Expected all six E32 graphs and a valid cached choice")
    if len({id(g) for g in graphs.values()}) != len(plans):
        raise ValueError("Each candidate requires an independent graph")
    resident = dict(graphs)
    try:
        reset()
        times = measure()
        if set(times) != set(plans):
            raise ValueError("Expected a complete resident comparison")
        if any(graphs[p] is not resident[p] for p in plans):
            raise ValueError("Graph changed during measurement")
        order = (cached, *(p for p in plans if p != cached))
        winner, _ = select({p: times[p] for p in order})
    finally:
        reset()
    return winner, resident[winner]
