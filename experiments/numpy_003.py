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
    max_Nt = max(sizes)
    buf0 = np.empty((max_Nt, L, 2), dtype=geno.dtype)
    buf1 = np.empty((max_Nt, L, 2), dtype=geno.dtype)
    buf0[:sizes[0]] = geno
    current_geno = buf0[:sizes[0]]
    cols = np.arange(L)[None, :]
    G = len(sizes) - 1
    H, A, Q = np.empty(G + 1), np.empty(G + 1), np.empty(G + 1)
    H[0], A[0], Q[0] = stats(current_geno, k, L_neu)
    pc = time.perf_counter
    use_buf1 = False
    for t in range(1, G + 1):
        Nt = sizes[t]
        t0 = pc()
        p1, p2 = choose_parents(current_geno, Nt, t, key, L_neu, s)
        t1 = pc()
        b1, b2 = gamete_bits(Nt, L, t, key)
        t2 = pc()
        next_geno = (buf0 if use_buf1 else buf1)[:Nt]
        next_geno[:, :, 0] = current_geno[p1[:, None], cols, b1]
        next_geno[:, :, 1] = current_geno[p2[:, None], cols, b2]
        current_geno = next_geno
        use_buf1 = not use_buf1
        t3 = pc()
        H[t], A[t], Q[t] = stats(current_geno, k, L_neu)
        t4 = pc()
        if timers is not None:
            for name, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                timers[name] += dt
    return H, A, Q, current_geno.copy()
