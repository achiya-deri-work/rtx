"""Persistent pack identities. Preserve the actual ordering for measurement."""


def histogram(profile, *, paired=False):
    """Ignore slot permutation, retaining empty slots, correlations and sample counts."""
    if profile is None:
        return None
    if paired:
        return sorted(
            [list(pair) for pair in sorted(zip(q, k, strict=True))] for q, k in profile
        )
    return sorted(sorted(row) for row in profile)
