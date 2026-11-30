"""Keep the routine packed benchmark bounded while preserving interaction coverage."""

import itertools

from benchmarks.bench_rtx_fa4 import CASES, LONG_CASES, PACKED_CASES, SUITES


def factors(case):
    assert case.packed and len(case.q_lengths) == 16
    assert case.q_lengths == case.k_lengths and sum(case.q_lengths) == 20480
    return max(case.q_lengths), case.causal, case.hkv, case.d


def test_packed_coverage():
    levels = [(2048, 8192), (False, True), (8, 2), (64, 128)]
    assert {factors(case) for case in PACKED_CASES.values()} == set(itertools.product(*levels))
    routine = [factors(CASES[k]) for k in SUITES["screen"] if k in PACKED_CASES]
    assert len(routine) == 8 and len(SUITES["screen"]) == 15
    assert len({r[1:] for r in routine}) == 8
    for i, j in itertools.combinations(range(4), 2):
        assert {(r[i], r[j]) for r in routine} == set(itertools.product(levels[i], levels[j]))


def test_sustained_long_batches_cover_every_factor_pair():
    rows = []
    for c in LONG_CASES.values():
        assert len(c.q_lengths) == 16 and c.q_lengths == c.k_lengths
        assert min(c.q_lengths) == 2048 and max(c.q_lengths) == 4096
        assert sum(c.q_lengths) == 49152
        rows.append((c.causal, c.hkv, c.d))
    for i, j in itertools.combinations(range(3), 2):
        assert len({(r[i], r[j]) for r in rows}) == 4


def test_short_benchmark_oracle_handles_fully_masked_prefix_and_empty_keys():
    import torch
    from benchmarks.bench_rtx_fa4 import Case, oracle

    case = Case(True, (4, 2), (1, 0), 2, 1, 8, True)
    q = torch.ones((6, 2, 8))
    k = torch.ones((1, 1, 8))
    v = torch.arange(8, dtype=torch.float32).view_as(k)
    out, dq, dk, dv = oracle(case, (q, k, v), torch.ones_like(q))
    expected = torch.zeros_like(q)
    expected[3] = v[0]
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(dq, torch.zeros_like(q))
    torch.testing.assert_close(dk, torch.zeros_like(k))
    torch.testing.assert_close(dv, torch.full_like(v, 2))
