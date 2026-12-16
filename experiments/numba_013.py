import time
import numpy as np
from numba import njit, prange

@njit(cache=False, parallel=True)
def _compute_allele_counts(neu, L_neu, k):
    N = neu.shape[0]
    c = np.zeros((L_neu, k), dtype=np.int64)
    for l in prange(L_neu):
        for i in range(N):
            c[l, neu[i, l, 0]] += 1
            c[l, neu[i, l, 1]] += 1
    return c

@njit(cache=False, parallel=True)
def _gather_genotypes(old_geno, p1, p2, b1, b2):
    Nt = p1.shape[0]
    L = old_geno.shape[1]
    new_geno = np.empty((Nt, L, 2), dtype=old_geno.dtype)
    for i in prange(Nt):
        p1_idx = p1[i]
        p2_idx = p2[i]
        for l in range(L):
            new_geno[i, l, 0] = old_geno[p1_idx, l, b1[i, l]]
            new_geno[i, l, 1] = old_geno[p2_idx, l, b2[i, l]]
    return new_geno

@njit(cache=False, parallel=True)
def _unpack_gamete_bits(lo, hi, Nt, L):
    bits = np.empty((Nt, L), dtype=np.uint8)
    for i in prange(Nt):
        for l in range(L):
            b = l // 64
            bit_idx = l % 64
            if bit_idx < 32:
                word = lo[i, b]
                bits[i, l] = (word >> bit_idx) & 1
            else:
                word = hi[i, b]
                bits[i, l] = (word >> (bit_idx - 32)) & 1
    return bits

def stats(geno, k, L_neu):
    """Neutral gene diversity, neutral allele count, mean deleterious frequency."""
    N = geno.shape[0]
    neu = geno[:, :L_neu, :]
    c = _compute_allele_counts(neu, L_neu, k)
    p = c / (2 * N)
    d = geno[:, L_neu:, :]
    q = d.mean() if d.size else 0.0
    return (1 - (p ** 2).sum(axis=1)).mean(), int((c > 0).sum()), q

def init_geno(counts, key):
    """Genotypes (N,L,2) with exactly the given counts, shuffled per locus."""
    L, k = counts.shape
    n = int(counts[0].sum())
    cum = np.cumsum(counts, axis=1)[:, :-1]
    alleles = (np.arange(n)[None, None, :] >= cum[:, :, None]).sum(axis=1).astype(np.uint8)
    r0, r1, _, _ = philox4x32(0, np.arange(n)[None, :], np.arange(L)[:, None], INIT, *key)
    order = np.argsort((r0.astype(np.uint64) << np.uint64(32)) | r1, axis=1, kind="stable")
    alleles = np.take_along_axis(alleles, order, axis=1)
    return alleles.reshape(L, n // 2, 2).transpose(1, 0, 2).copy()

def choose_parents(geno, Nt, t, key, L_neu, s):
    Np = geno.shape[0]
    u1, u2, _, _ = philox4x32(t, np.arange(Nt), 0, PARENT, *key)
    d = geno[:, L_neu:, :]
    n_hom = (d[:, :, 0] & d[:, :, 1]).sum(axis=1)
    cum = np.cumsum((1.0 - s) ** n_hom)
    pick = lambda u: np.minimum(np.searchsorted(cum, u / 2.0**32 * cum[-1], side="right"), Np - 1)
    return pick(u1), pick(u2)

def gamete_bits(Nt, L, t, key):
    nb = (L + 63) // 64
    w = philox4x32(t, np.arange(Nt)[:, None], np.arange(nb)[None, :], GAMETE, *key)
    return _unpack_gamete_bits(w[0], w[1], Nt, L), _unpack_gamete_bits(w[2], w[3], Nt, L)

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
        geno = _gather_genotypes(geno, p1, p2, b1, b2)
        t3 = pc()
        H[t], A[t], Q[t] = stats(geno, k, L_neu)
        t4 = pc()
        if timers is not None:
            for name, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                timers[name] += dt
    return H, A, Q, geno