import numpy as np
from numba import njit, prange

@njit(cache=False, parallel=True)
def _compute_allele_counts(neu, L_neu, k, out_c):
    for l in prange(L_neu):
        for i in range(neu.shape[0]):
            out_c[l, neu[i, l, 0]] += 1
            out_c[l, neu[i, l, 1]] += 1

@njit(cache=False, parallel=True)
def _gather_genotypes(old_geno, p1, p2, b1, b2, new_geno):
    Nt = new_geno.shape[0]
    L = new_geno.shape[1]
    for i in prange(Nt):
        p1_i = p1[i]
        p2_i = p2[i]
        for l in range(L):
            new_geno[i, l, 0] = old_geno[p1_i, l, b1[i, l]]
            new_geno[i, l, 1] = old_geno[p2_i, l, b2[i, l]]

def make_counts(L, N0, k, rng, alpha=0.5):
    f = rng.dirichlet(np.full(k, alpha), size=L)
    return np.array([rng.multinomial(2 * N0, f[l]) for l in range(L)])

def init_geno(counts, key):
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
    def unpack(lo, hi):
        words = np.stack((lo, hi), axis=2).astype("<u4")
        return np.unpackbits(words.view(np.uint8).reshape(Nt, -1), axis=1,
                             count=L, bitorder="little")
    return unpack(w[0], w[1]), unpack(w[2], w[3])

def stats(geno, k, L_neu):
    N = geno.shape[0]
    neu = geno[:, :L_neu, :]
    c = np.zeros((L_neu, k), dtype=np.int64)
    _compute_allele_counts(neu, L_neu, k, c)
    p = c / (2 * N)
    d = geno[:, L_neu:, :]
    q = d.mean() if d.size else 0.0
    return (1 - (p ** 2).sum(axis=1)).mean(), int(np.count_nonzero(c)), q

def simulate(sizes, counts, rep, exp, s=0.0, del_counts=None, timers=None):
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
        _gather_genotypes(geno, p1, p2, b1, b2, new_geno)
        geno = new_geno
        t3 = pc()
        H[t], A[t], Q[t] = stats(geno, k, L_neu)
        t4 = pc()
        if timers is not None:
            for name, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                timers[name] += dt
    return H, A, Q, geno