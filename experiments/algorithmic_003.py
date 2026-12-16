import numpy as np

def simulate_neutral_counts(sizes, counts, rep, exp):
    L, k = counts.shape
    G = len(sizes) - 1
    history = np.empty((G + 1, L, k), dtype=counts.dtype)
    history[0] = counts
    H = np.empty(G + 1, dtype=np.float64)
    A = np.empty(G + 1, dtype=np.int64)
    p0 = counts / (2 * sizes[0])
    H[0] = float((1.0 - (p0 ** 2).sum(axis=1)).mean())
    A[0] = int((counts > 0).sum())
    seed = (int(exp) * 1000003 + int(rep)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    for t in range(1, G + 1):
        Nt = sizes[t]
        Nt_prev = sizes[t - 1]
        c_prev = history[t - 1]
        freqs = c_prev / (2.0 * Nt_prev)
        c_next = rng.multinomial(2 * Nt, freqs)
        history[t] = c_next
        p = c_next / (2.0 * Nt)
        H[t] = float((1.0 - (p ** 2).sum(axis=1)).mean())
        A[t] = int((c_next > 0).sum())
    return H, A, history
