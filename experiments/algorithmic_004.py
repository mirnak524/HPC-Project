import numpy as np

def simulate_neutral_counts(sizes, counts, rep, exp):
    """
    Standalone neutral allele-count simulation using multinomial sampling.
    Evolves allele counts independently across loci without individual genotype tracking.
    """
    L, k = counts.shape
    G = len(sizes) - 1
    history = np.empty((G + 1, L, k), dtype=counts.dtype)
    history[0] = counts

    rng = np.random.default_rng((exp, rep))

    for t in range(1, G + 1):
        N_prev = sizes[t - 1]
        N_curr = sizes[t]
        prev_counts = history[t - 1]
        p = prev_counts.astype(np.float64) / (2 * N_prev)
        history[t] = rng.multinomial(2 * N_curr, p)

    total_copies = 2 * sizes[:, None, None]
    p_hist = history.astype(np.float64) / total_copies
    H = 1.0 - (p_hist ** 2).sum(axis=2).mean(axis=1)
    A = (history > 0).sum(axis=(1, 2)).astype(np.float64)

    return H, A, history
