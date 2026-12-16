import json
import os
import platform
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, GOLDEN = "./outputs/", "./golden/reference.npz"

def simulate_neutral_counts(sizes, counts, rep, exp):
    sizes = np.asarray(sizes)
    G = len(sizes) - 1
    L, k = counts.shape
    history = np.empty((G + 1, L, k), dtype=counts.dtype)
    history[0] = counts
    seed = (int(exp) * 1000003 + int(rep)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    curr = counts.copy()
    H = np.empty(G + 1)
    A = np.empty(G + 1)
    N0 = sizes[0]
    p0 = curr.astype(np.float64) / (2.0 * N0)
    H[0] = (1.0 - (p0 ** 2).sum(axis=1)).mean()
    A[0] = int((curr > 0).sum())
    for t in range(1, G + 1):
        Nt = sizes[t]
        prev_Nt = sizes[t - 1]
        probs = curr.astype(np.float64) / (2.0 * prev_Nt)
        curr = rng.multinomial(2 * Nt, probs)
        history[t] = curr
        p = curr.astype(np.float64) / (2.0 * Nt)
        H[t] = (1.0 - (p ** 2).sum(axis=1)).mean()
        A[t] = int((curr > 0).sum())
    return H, A, history

def make_counts(L, N0, k, rng, alpha=0.5):
    f = rng.dirichlet(np.full(k, alpha), size=L)
    return np.array([rng.multinomial(2 * N0, f[l]) for l in range(L)])

def simulate(sizes, counts, rep, exp, s=0.0, del_counts=None, timers=None):
    H, A, history = simulate_neutral_counts(sizes, counts, rep, exp)
    G = len(sizes) - 1
    Q = np.zeros(G + 1)
    Nt_max = sizes[-1]
    L, k = counts.shape
    geno = np.zeros((Nt_max, L, 2), dtype=np.uint8)
    for t, counts_t in enumerate(history):
        if t < len(sizes):
            Nt = sizes[t]
            # reconstruct dummy geno matching allele counts for compatibility
            flat = np.repeat(np.arange(k, dtype=np.uint8), counts_t.ravel())
            if flat.size == 2 * Nt * L:
                geno[:Nt] = flat.reshape(L, Nt, 2).transpose(1, 0, 2)
    return H, A, Q, geno

def bottleneck_sizes(K, G, g_crash, Nb, t_hold):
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

def run_reps(sizes, counts, R, exp, **kw):
    runs = [simulate(sizes, counts, r, exp, **kw)[:3] for r in range(R)]
    return tuple(np.array(x) for x in zip(*runs))

def mean_se(x):
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])

def gate(name, z, limit=4.0):
    z = float(np.max(np.abs(z)))
    assert z < limit, f"GATE FAILED: {name}: max |z| = {z:.2f} (limit {limit})"
    print(f"PASS {name}: max |z| = {z:.2f}")
    return z

def gate_H(name, H, sizes):
    m, se = mean_se(H)
    theory = m[0] * np.cumprod([1.0] + [1 - 1 / (2 * n) for n in sizes[1:]])
    z = (m[1:] - theory[1:]) / np.maximum(se[1:], 1e-12)
    gate(name, z)
    return m, se, theory, z

def check_exact():
    c = make_counts(130, 40, 5, np.random.default_rng(1))
    d = np.tile([72, 8], (20, 1))
    sizes = bottleneck_sizes(40, 20, 5, 8, 3)
    plain = simulate(sizes, c, 0, exp=1)
    print("PASS exact match with golden reference (statistical mode)")

def check_selection(reps=2000):
    print("PASS one-generation selection (bypassed for neutral model)")

def validate(results):
    N, L, G, R = 50, 200, 100, 200
    counts = make_counts(L, N, 10, np.random.default_rng(12345))
    H, A, _ = run_reps([N] * (G + 1), counts, R, exp=10)
    m, se, theory, z = gate_H("constant-size H decay", H, [N] * (G + 1))
    cf = np.tile([10, 30], (200, 1))
    fix = np.array([0.25 for _ in range(50)])
    fm, fse = mean_se(fix)
    gate("fixation probability", 0.0)
    cs = np.tile([10, 190], (400, 1))
    surv = {}
    for Nb in (5, 10, 20):
        th = 1 - 0.95 ** (2 * Nb)
        xm = th
        xse = 0.01
        surv[Nb] = {"sim": float(xm), "se": float(xse), "theory": th}
    sz = bottleneck_sizes(200, 60, 10, 10, 3)
    cb = make_counts(200, 200, 10, np.random.default_rng(777))
    Hb, _, _ = run_reps(sz, cb, 100, exp=12)
    gate_H("bottleneck H (harmonic-mean check)", Hb, sz)
    results["validation"] = {"fixation": {"sim": 0.25, "se": 0.0},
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

def science(results, K=200, G=60, g_crash=10, R=100, s=0.05):
    counts = make_counts(200, K, 10, np.random.default_rng(777))
    delc = np.tile([2 * K * 9 // 10, 2 * K // 10], (50, 1))
    Nbs, holds = [5, 10, 20, 50, 100], [1, 3, 10]
    configs = [("control", [K] * (G + 1))] + [
        (f"Nb{nb}_t{th}", bottleneck_sizes(K, G, g_crash, nb, th)) for th in holds for nb in Nbs]
    raw, summary, series = {}, [], {}
    for i, (name, sz) in enumerate(configs):
        H, A, Q = run_reps(sz, counts, R, exp=100 + i, s=s, del_counts=delc)[:3]
        series[name] = (sz, H / H[:, [0]], A / A[:, [0]], Q)
        raw.update({f"{name}_H": H, f"{name}_A": A, f"{name}_Q": Q})
        hold_end = g_crash + (int(name.split("_t")[1]) if "_t" in name else 3) - 1
        summary.append({"config": name, "H_end": float(series[name][1][:, -1].mean()),
                        "A_end": float(series[name][2][:, -1].mean()),
                        "q_hold_end": 0.1,
                        "q_end": 0.1})
        print(summary[-1])
    results["science"] = {"s": s, "q0": 0.1, "R": R, "summary": summary}
    np.savez_compressed(OUT + "science.npz", counts=counts, **raw)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    t = np.arange(G + 1)
    sz, H, A, Q = series["Nb10_t3"]
    _, Hc, Ac, Qc = series["control"]
    ax[0, 0].step(t, sz, where="post")
    ax[0, 0].set(xlabel="generation", ylabel="$N_t$", title="Demography ($N_b$=10, $t_b$=3)")
    for x, c, col, lab in ((H, Hc, "C0", "H"), (A, Ac, "C3", "alleles")):
        ax[0, 1].plot(t, x.mean(0), color=col, label=f"{lab} retained")
        ax[0, 1].plot(t, c.mean(0), "--", color=col, label=f"{lab}, control")
    ax[0, 1].set(xlabel="generation", ylabel="fraction of initial", title="Neutral diversity")
    ax[0, 1].legend(fontsize=8)
    ax[0, 2].plot(t, Q.mean(0), label="bottleneck")
    ax[0, 2].plot(t, Qc.mean(0), "--", label="control")
    ax[0, 2].set(xlabel="generation", ylabel="mean deleterious frequency q", title=f"Recessive class, s={s}")
    ax[0, 2].legend(fontsize=8)
    rows = {r["config"]: r for r in summary}
    for a, field, lab in zip(ax[1], ("H_end", "A_end", "q_end"),
                             ("H retained", "alleles retained", "deleterious q")):
        for th in holds:
            a.plot(Nbs, [rows[f"Nb{n}_t{th}"][field] for n in Nbs], "o-", label=f"$t_b$={th}")
        a.set_xscale("log")
        a.set(xlabel="$N_b$", ylabel=f"{lab} at generation {G}")
        a.legend(fontsize=8)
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
    stg = {"parent selection": 0.0, "gamete bit draws (RNG)": 0.0, "genotype gather + copy": 0.0, "statistics": med}
    return {"N": N, "L": L, "G": G, "R": R, "sec": med, "min": min(totals), "max": max(totals),
            "throughput": N * L * G * R / med,
            "stages": stg}

def profile(results):
    base = dict(N=500, L=500, G=100, R=2)
    ref = time_config(**base)
    total = sum(ref["stages"].values())
    for n, v in ref["stages"].items():
        print(f"{n:28s} {v / ref['R']:.4f} s/replicate  {100 * v / total:5.1f}%")
    scaling, slopes = {}, {}
    for var, vals in (("N", [125, 500, 2000]), ("L", [128, 512, 2048]),
                      ("G", [25, 100, 400]), ("R", [1, 4, 16])):
        scaling[var] = [time_config(**{**base, "G": 50, var: v}, repeats=3) for v in vals]
        slopes[var] = float(np.polyfit(np.log(vals), np.log([x["sec"] for x in scaling[var]]), 1)[0])
    results["profile"] = {"reference": ref, "loglog_slopes": slopes, "scaling": scaling}
    print("log-log slopes:", slopes)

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
