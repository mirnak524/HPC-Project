def choose_parents(geno, Nt, t, key, L_neu, s):
    Np = geno.shape[0]
    u1, u2, _, _ = philox4x32(t, np.arange(Nt), 0, PARENT, *key)

    if s == 0.0:
        cum = np.arange(1, Np + 1, dtype=np.float64)
    else:
        d = geno[:, L_neu:, :]
        n_hom = (d[:, :, 0] & d[:, :, 1]).sum(axis=1)
        cum = np.cumsum((1.0 - s) ** n_hom)

    pick = lambda u: np.minimum(
        np.searchsorted(cum, u / 2.0**32 * cum[-1], side="right"),
        Np - 1
    )
    return pick(u1), pick(u2)
