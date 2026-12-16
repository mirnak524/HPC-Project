from numba import njit, prange

@njit(cache=False, parallel=True)
def _compute_allele_counts(neu, L_neu, k):
    c = np.zeros((L_neu, k), dtype=np.int64)
    for l in prange(L_neu):
        for i in range(neu.shape[0]):
            for j in range(2):
                allele = neu[i, l, j]
                c[l, allele] += 1
    return c

def stats(geno, k, L_neu):
    """Neutral gene diversity, neutral allele count, mean deleterious frequency."""
    N = geno.shape[0]
    neu = geno[:, :L_neu, :]
    c = _compute_allele_counts(neu, L_neu, k)
    p = c / (2 * N)
    d = geno[:, L_neu:, :]
    q = d.mean() if d.size else 0.0
    return (1 - (p ** 2).sum(axis=1)).mean(), int((c > 0).sum()), q