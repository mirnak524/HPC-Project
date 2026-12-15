def simulate(sizes, counts, rep, exp, s=0.0, del_counts=None, timers=None):
    """sizes[t] = population size at generation t; sizes[0] matches counts."""
    key = (exp, rep)
    L_neu, k = counts.shape
    full = counts
    if del_counts is not None:
        pad = np.zeros((len(del_counts), k), counts.dtype)
        pad[:, :2] = del_counts
        full = np.vstack((counts, pad))
    L = len(full)
    geno = init_geno(full, key)
    assert geno.shape[0] == sizes[0], "sizes[0] must match the initial counts"
    cols = np.arange(L)[None, :]
    stride_L = L * 2
    col_offsets = np.arange(0, stride_L, 2, dtype=np.intp)[None, :]
    G = len(sizes) - 1
    H, A, Q = np.empty(G + 1), np.empty(G + 1), np.empty(G + 1)
    H[0], A[0], Q[0] = stats(geno, k, L_neu)
    pc = time.perf_counter
    for t in range(1, G + 1):
        Nt = sizes[t]
        t0 = pc()
        p1, p2 = choose_parents(geno, Nt, t, key, L_neu, s)
        t1 = pc()
        b1, b2 = gamete_bits(Nt, L, t, key)
        t2 = pc()
        flat = geno.ravel()
        idx1 = p1[:, None] * stride_L + col_offsets + b1.astype(np.intp, copy=False)
        idx2 = p2[:, None] * stride_L + col_offsets + b2.astype(np.intp, copy=False)
        new_geno = np.empty((Nt, L, 2), dtype=geno.dtype)
        new_geno[..., 0] = flat[idx1]
        new_geno[..., 1] = flat[idx2]
        geno = new_geno
        t3 = pc()
        H[t], A[t], Q[t] = stats(geno, k, L_neu)
        t4 = pc()
        if timers is not None:
            for name, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                timers[name] += dt
    return H, A, Q, geno