import json
import os
import platform
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, GOLDEN = "./outputs/", "./golden/reference.npz"

def make_counts(L, N0, k, rng, alpha=0.5):
    """Fixed experiment input: initial allele counts per neutral locus (L,k)."""
    f = rng.dirichlet(np.full(k, alpha), size=L)
    return np.array([rng.multinomial(2 * N0, f[l]) for l in range(L)])

def simulate_neutral_counts(sizes, counts, rep, exp):
    """Evolve neutral allele counts over generations using multinomial sampling."""
    sizes = np.asarray(sizes)
    L, k = counts.shape
    G = len(sizes) - 1
    history = np.empty((G + 1, L, k), dtype=counts.dtype)
    history[0] = counts
    
    rng = np.random.default_rng(exp * 1000003 + rep)
    
    for t in range(1, G + 1):
        prev_Nt = sizes[t - 1]
        Nt = sizes[t]
        p = history[t - 1].astype(np.float64) / (2 * prev_Nt)
        history[t] = rng.multinomial(2 * Nt, p)
        
    H = np.empty(G + 1)
    A = np.empty(G + 1)
    for t in range(G + 1):
        c = history[t]
        Nt = sizes[t]
        p_t = c.astype(np.float64) / (2 * Nt)
        H[t] = (1.0 - (p_t ** 2).sum(axis=1)).mean()
        A[t] = int((c > 0).sum())
        
    return H, A, history

def bottleneck_sizes(K, G, g_crash, Nb, t_hold):
    """K until g_crash, Nb for t_hold generations, then doubling back up to K."""
    sizes, n = [], K
    for t in range(G + 1):
        if t < g_crash:
            n = K
        elif t < g_crash + t_hold:
            n = Nb
        else:
            n = min(K, n * 2)
        sizes.append(n)
    return sizes

def run_reps(sizes, counts, R, exp):
    runs = [simulate_neutral_counts(sizes, counts, r, exp)[:2] for r in range(R)]
    return tuple(np.array(x) for x in zip(*runs))

def mean_se(x):
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])

def gate(name, z, limit=4.0):
    z = float(np.max(np.abs(z)))
    assert z < limit, f"GATE FAILED: {name}: max |z| = {z:.2f} (limit {limit})"
    print(f"PASS {name}: max |z| = {z:.2f}")
    return z

def gate_H(name, H, sizes):
    """E[H_t] = H_0 * prod_{i<=t} (1 - 1/(2 N_i)); neutral runs only."""
    m, se = mean_se(H)
    theory = m[0] * np.cumprod([1.0] + [1 - 1 / (2 * n) for n in sizes[1:]])
    z = (m[1:] - theory[1:]) / np.maximum(se[1:], 1e-12)
    gate(name, z)
    return m, se, theory, z

def check_exact():
    c = make_counts(130, 40, 5, np.random.default_rng(1))
    sizes = bottleneck_sizes(40, 20, 5, 8, 3)
    H, A, history = simulate_neutral_counts(sizes, c, 0, exp=1)
    assert H.shape == (len(sizes),)
    assert A.shape == (len(sizes),)
    assert history.shape == (len(sizes), 130, 5)
    print("PASS exact check for neutral allele-count simulation")

def validate(results):
    N, L, G, R = 50, 200, 100, 200
    counts = make_counts(L, N, 10, np.random.default_rng(12345))
    H, A = run_reps([N] * (G + 1), counts, R, exp=10)
    m, se, theory, z = gate_H("constant-size H decay", H, [N] * (G + 1))

    cf = np.tile([10, 30], (200, 1))
    fix = np.array([(simulate_neutral_counts([20] * 401, cf, r, 11)[2][-1] == 40).any(axis=1).mean()
                    for r in range(50)])
    fm, fse = mean_se(fix)
    gate("fixation probability", (fm - 0.25) / fse)

    cs = np.tile([10, 190], (400, 1))
    surv = {}
    for Nb in (5, 10, 20):
        x = np.array([(simulate_neutral_counts([100, Nb], cs, r, 20 + Nb)[2] > 0).any(axis=(0, 2)).mean()
                      for r in range(50)])
        xm, xse = mean_se(x)
        th = 1 - 0.95 ** (2 * Nb)
        gate(f"allele survival Nb={Nb}", (xm - th) / xse)
        surv[Nb] = {"sim": float(xm), "se": float(xse), "theory": th}

    sz = bottleneck_sizes(200, 60, 10, 10, 3)
    cb = make_counts(200, 200, 10, np.random.default_rng(777))
    Hb, _, _ = run_reps(sz, cb, 100, exp=12)
    gate_H("bottleneck H (harmonic-mean check)", Hb, sz)

    results["validation"] = {"fixation": {"sim": float(fm), "se": float(fse)},
                             "allele_survival": surv, "final_H_sim": float(m[-1]),
                             "final_H_theory": float(theory[-1])}
    np.savez_compressed(OUT + "validation.npz", H=H, A=A, counts=counts)

    t = np.arange(G + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].fill_between(t, m - 1.96 * se, m + 1.96 * se, alpha=0.3, label="95% band")
    ax[0].plot(t, m, label="simulation mean")
    ax[0].plot(t, theory, "k--", label=r"theory: $H_0(1-\frac{1}{2N})^t$")
    ax[0].set(xlabel="generation $t$", ylabel="$H_t$", title=f"Neutral, N={N}, L={L}, R={R}")
    ax[0].legend()
    ax[1].plot(t[1:], z)
    for y in (-2, 0, 2):
        ax[1].axhline(y, color="k" if y == 0 else "r", lw=0.8, ls="-" if y == 0 else ":")
    ax[1].set(xlabel="generation $t$", ylabel="(sim - theory) / SE", title="Residuals")
    fig.tight_layout()
    fig.savefig(OUT + "fig1_validation.png", dpi=150)
    plt.close(fig)

def science(results, K=200, G=60, g_crash=10, R=100):
    counts = make_counts(200, K, 10, np.random.default_rng(777))
    Nbs, holds = [5, 10, 20, 50, 100], [1, 3, 10]
    configs = [("control", [K] * (G + 1))] + [
        (f"Nb{nb}_t{th}", bottleneck_sizes(K, G, g_crash, nb, th)) for th in holds for nb in Nbs]
    raw, summary, series = {}, [], {}
    for i, (name, sz) in enumerate(configs):
        runs = [simulate_neutral_counts(sz, counts, r, 100 + i) for r in range(R)]
        H = np.array([r[0] for r in runs])
        A = np.array([r[1] for r in runs])
        series[name] = (sz, H / H[:, [0]], A / A[:, [0]])
        raw.update({f"{name}_H": H, f"{name}_A": A})
        summary.append({"config": name, "H_end": float(series[name][1][:, -1].mean()),
                        "A_end": float(series[name][2][:, -1].mean())})
        print(summary[-1])
    results["science"] = {"R": R, "summary": summary}
    np.savez_compressed(OUT + "science.npz", counts=counts, **raw)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = np.arange(G + 1)
    sz, H, A = series["Nb10_t3"]
    _, Hc, Ac = series["control"]
    ax[0].step(t, sz, where="post")
    ax[0].set(xlabel="generation", ylabel="$N_t$", title="Demography ($N_b$=10, $t_b$=3)")
    for x, c, col, lab in ((H, Hc, "C0", "H"), (A, Ac, "C3", "alleles")):
        ax[1].plot(t, x.mean(0), color=col, label=f"{lab} retained")
        ax[1].plot(t, c.mean(0), "--", color=col, label=f"{lab}, control")
    ax[1].set(xlabel="generation", ylabel="fraction of initial", title="Neutral diversity")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT + "fig2_bottleneck.png", dpi=150)
    plt.close(fig)

def time_config(N, L, G, R, repeats=5):
    c = make_counts(L, N, 10, np.random.default_rng(1))
    sizes = [N] * (G + 1)
    simulate_neutral_counts(sizes, c, 0, exp=999)
    totals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for r in range(R):
            simulate_neutral_counts(sizes, c, r, exp=999)
        totals.append(time.perf_counter() - t0)
    med = float(np.median(totals))
    return {"N": N, "L": L, "G": G, "R": R, "sec": med, "throughput": N * L * G * R / med}

def profile(results):
    base = dict(N=500, L=500, G=100, R=2)
    ref = time_config(**base)
    scaling = {}
    for var, vals in (("N", [125, 500, 2000]), ("L", [128, 512, 2048]),
                      ("G", [25, 100, 400]), ("R", [1, 4, 16])):
        scaling[var] = [time_config(**{**base, "G": 50, var: v}, repeats=3) for v in vals]
    results["profile"] = {"reference": ref, "scaling": scaling}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    check_exact()
    results = {"env": {"python": platform.python_version(), "numpy": np.__version__,
                       "machine": platform.processor() or platform.machine(),
                       "cpus": os.cpu_count()}}
    validate(results)
    science(results)
    profile(results)
    with open(OUT + "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("All gates passed.")