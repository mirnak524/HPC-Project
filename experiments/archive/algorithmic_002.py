import numpy as np

def simulate_neutral_counts(sizes, counts, rep, exp):
    seed = (int(exp) * 73856093) ^ (int(rep) * 19349663)
    seed = seed & 0xFFFFFFFF
    rng = np.random.default_rng(seed)

    G = len(sizes) - 1
    L, k = counts.shape

    history = np.empty((G + 1, L, k), dtype=counts.dtype)
    history[0] = counts

    H = np.empty(G + 1)
    A = np.empty(G + 1)

    p0 = history[0].astype(np.float64) / (2 * sizes[0])
    H[0] = float((1.0 - (p0 ** 2).sum(axis=1)).mean())
    A[0] = int((history[0] > 0).sum())

    for t in range(1, G + 1):
        Nt = sizes[t]
        Nt_prev = sizes[t - 1]
        
        prev_counts = history[t - 1]
        pvals = prev_counts.astype(np.float64) / (2 * Nt_prev)
        
        next_counts = rng.multinomial(2 * Nt, pvals)
        history[t] = next_counts

        p = next_counts.astype(np.float64) / (2 * Nt)
        H[t] = float((1.0 - (p ** 2).sum(axis=1)).mean())
        A[t] = int((next_counts > 0).sum())

    return H, A, history
