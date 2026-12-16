
import numpy as np


def simulate_neutral_counts(sizes, counts, rep, exp):
    """
    Neutral Wright-Fisher simulation using allele counts instead
    of individual genotypes.

    Each locus evolves independently through multinomial sampling.
    """

    sizes = np.asarray(sizes, dtype=int)
    counts = np.asarray(counts, dtype=np.int64)

    L, k = counts.shape
    G = len(sizes) - 1

    assert counts.shape == (L, k)
    assert np.all(counts >= 0)
    assert np.all(counts.sum(axis=1) == 2 * sizes[0])

    # Independent, reproducible random stream per experiment/replicate.
    rng = np.random.default_rng(
        np.random.SeedSequence([int(exp), int(rep)])
    )

    # Save allele counts at every generation.
    history = np.empty((G + 1, L, k), dtype=np.int64)
    history[0] = counts

    for t in range(1, G + 1):
        previous_N = sizes[t - 1]
        next_N = sizes[t]
        next_counts = np.empty((L, k), dtype=np.int64)

        for locus in range(L):
            probabilities = history[t - 1, locus] / (2 * previous_N)
            next_counts[locus] = rng.multinomial(
                2 * next_N,
                probabilities
            )

        history[t] = next_counts

    # Calculate the same statistics as the individual-based model.
    frequencies = history / (2 * sizes[:, None, None])
    H = (1 - (frequencies ** 2).sum(axis=2)).mean(axis=1)
    A = (history > 0).sum(axis=(1, 2))

    return H, A, history
