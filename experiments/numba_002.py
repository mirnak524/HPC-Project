import numpy as np
from numba import njit, prange

@njit(cache=True)
def _compute_c(neu, L_neu, k, c):
    c.fill(0)
    N = neu.shape[0]
    for i in range(N):
        for l in range(L_neu):
            a0 = neu[i, l, 0]
            a1 = neu[i, l, 1]
            c[l, a0] += 1
            c[l, a1] += 1

@njit(parallel=True, cache=True)
def _gather_geno(old_geno, p1, p2, b1, b2, new_geno):
    Nt = new_geno.shape[0]
    L = old_geno.shape[1]
    for i in prange(Nt):
        parent1 = p1[i]
        parent2 = p2[i]
        for l in range(L):
            new_geno[i, l, 0] = old_geno[parent1, l, b1[i, l]]
            new_geno[i, l, 1] = old_geno[parent2, l, b2[i, l]]


def stats(geno, k, L_neu):
    """Neutral gene diversity, neutral allele count, mean deleterious frequency."""
    N = geno.shape[0]
    neu = geno[:, :L_neu, :]
    c = np.empty((L_neu, k), dtype=np.int64)
    _compute_c(neu, L_neu, k, c)
    p = c / (2 * N)
    d = geno[:, L_neu:, :]
    q = d.mean() if d.size else 0.0
    return (1 - (p ** 2).sum(axis=1)).mean(), int((c > 0).sum()), q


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
        new_geno = np.empty((Nt, L, 2), dtype=geno.dtype)
        _gather_geno(geno, p1, p2, b1, b2, new_geno)
        geno = new_geno
        t3 = pc()
        H[t], A[t], Q[t] = stats(geno, k, L_neu)
        t4 = pc()
        if timers is not None:
            for name, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                timers[name] += dt
    return H, A, Q, geno