import numpy as np

def simulate_neutral_counts(sizes, counts, rep, exp):
    G = len(sizes) - 1
    L, k = counts.shape
    
    history = np.empty((G + 1, L, k), dtype=np.int64)
    history[0] = counts
    
    H = np.empty(G + 1)
    A = np.empty(G + 1)
    
    p0 = counts.astype(np.float64) / (2 * sizes[0])
    H[0] = (1.0 - (p0 ** 2).sum(axis=1)).mean()
    A[0] = int((counts > 0).sum())
    
    seed = (int(exp) * 1000003 + int(rep)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    
    current_counts = counts.copy()
    
    for t in range(1, G + 1):
        N_prev = sizes[t - 1]
        N_curr = sizes[t]
        
        probs = current_counts.astype(np.float64) / (2 * N_prev)
        probs = np.maximum(probs, 0.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        probs /= row_sums
        
        n_trials = 2 * N_curr
        current_counts = rng.multinomial(n_trials, probs)
        
        history[t] = current_counts
        
        p = current_counts.astype(np.float64) / (2 * N_curr)
        H[t] = (1.0 - (p ** 2).sum(axis=1)).mean()
        A[t] = int((current_counts > 0).sum())
        
    return H, A, history
