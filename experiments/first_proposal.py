
def stats(geno, k, L_neu):
    """Neutral gene diversity, neutral allele count, mean deleterious frequency."""
    N = geno.shape[0]
    neu = geno[:, :L_neu, :]
    idx = (neu.astype(np.int32) + (np.arange(L_neu) * k)[None, :, None]).ravel()
    c = np.bincount(idx, minlength=L_neu * k).reshape(L_neu, k)
    p = c / (2 * N)
    p **= 2
    d = geno[:, L_neu:, :]
    q = d.mean() if d.size else 0.0
    return (1.0 - p.sum(axis=1)).mean(), int((c > 0).sum()), q
