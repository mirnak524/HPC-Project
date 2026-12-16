def stats(geno, k, L_neu):
    """Neutral gene diversity, neutral allele count, mean deleterious frequency."""
    N = geno.shape[0]
    neu = geno[:, :L_neu, :]
    c = np.empty((L_neu, k), dtype=np.int64)
    for l in range(L_neu):
        c[l] = np.bincount(neu[:, l, :].ravel(), minlength=k)
    p = c / (2 * N)
    d = geno[:, L_neu:, :]
    q = d.mean() if d.size else 0.0
    return (1 - (p ** 2).sum(axis=1)).mean(), int(np.count_nonzero(c)), q