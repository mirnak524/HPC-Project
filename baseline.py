""" 
Baseline Individual-Based Wright Fisher Model

Describes a population with discrete, nonoverlapping generations where parents 
are chosen via random sampling with replacement. With each generation, the 
population is superseded by the offspring of the previous generation. The 
population is characterized by the current number of each allelic type. Types 
are sampled binomially from the parental generation when there are two allelic
types, and multinomial sampling when there are more than two alleles. 

"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "./outputs/"

# ----- model -----
def make_counts(L, N0, k, rng, alpha=0.5):
    """Initial allele counts per locus (L,k); small alpha -> many rare alleles."""
    f = rng.dirichlet(np.full(k, alpha), size=L)
    return np.array([rng.multinomial(2 * N0, f[l]) for l in range(L)])

def init_geno(counts, rng):
    """Genotypes (N, L, 2) with exactly the given allele counts, shuffled."""
    L, k = counts.shape
    n = int(counts[0].sum())
    cum = np.cumsum(counts, axis=1)[:, :-1]
    alleles = (np.arange(n)[None, None, :] >= cum[:, :, None]).sum(axis=1).astype(np.uint8)
    alleles = rng.permuted(alleles, axis=1)
    return alleles.reshape(L, n // 2, 2).transpose(1, 0, 2).copy()

def stats(geno, k):
    """Mean gene diversity H = 1 - sum p^2 over loci, and total alleles present."""
    N, L, _ = geno.shape
    idx = (geno.astype(np.int32) + (np.arange(L) * k)[None, :, None]).ravel()
    c = np.bincount(idx, minlength=L * k).reshape(L, k)
    p = c / (2 * N)
    return (1 - (p ** 2).sum(axis=1)).mean(), int((c > 0).sum())

def simulate(sizes, counts, seed, timers=None):
    """sizes[t] = population size at generation t (sizes[0] matches counts)."""
    rng = np.random.default_rng(seed)
    L, k = counts.shape
    geno = init_geno(counts, rng)
    cols = np.arange(L)[None, :]
    G = len(sizes) - 1
    H = np.empty(G + 1)
    A = np.empty(G + 1)
    H[0], A[0] = stats(geno, k)
    pc = time.perf_counter
    for t in range(1, G + 1):
        Nt, Np = sizes[t], geno.shape[0]
        t0 = pc()
        p1 = rng.integers(0, Np, Nt)
        p2 = rng.integers(0, Np, Nt)
        t1 = pc()
        b1 = rng.integers(0, 2, (Nt, L))
        b2 = rng.integers(0, 2, (Nt, L))
        t2 = pc()
        a1 = geno[p1[:, None], cols, b1]
        a2 = geno[p2[:, None], cols, b2]
        geno = np.stack((a1, a2), axis=2)
        t3 = pc()
        H[t], A[t] = stats(geno, k)
        t4 = pc()
        if timers is not None:
            timers["parent selection"] += t1 - t0
            timers["gamete bit draws (RNG)"] += t2 - t1
            timers["genotype gather + copy"] += t3 - t2
            timers["statistics"] += t4 - t3
    return H, A, geno

def bottleneck_sizes(K, G, g_crash, Nb, t_hold):
    """K until g_crash, Nb for t_hold gens, then doubling back up to K."""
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

def run_reps(sizes, counts, R, seed0):
    H, A = [], []
    for r in range(R):
        h, a, _ = simulate(sizes, counts, seed0 + r)
        H.append(h)
        A.append(a)
    return np.array(H), np.array(A)

def mean_se(x):
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])

results = {}

# ----- 1. validation vs theory -----
N, L, G, R, k = 50, 200, 100, 200, 10
counts = make_counts(L, N, k, np.random.default_rng(12345))
H, A = run_reps([N] * (G + 1), counts, R, seed0=1000)
Hm, Hse = mean_se(H)
H0 = Hm[0]
t = np.arange(G + 1)
theory = H0 * (1 - 1 / (2 * N)) ** t
z = np.where(Hse > 0, (Hm - theory) / np.where(Hse > 0, Hse, 1), 0.0)
results["validation"] = {
    "N": N, "L": L, "G": G, "R": R, "k": k, "H0": float(H0),
    "frac_gens_within_2SE": float((np.abs(z[1:]) < 2).mean()),
    "mean_z": float(z[1:].mean()),
    "max_abs_z": float(np.abs(z[1:]).max()),
    "H_final_sim": float(Hm[-1]), "H_final_theory": float(theory[-1]),
}

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].fill_between(t, Hm - 1.96 * Hse, Hm + 1.96 * Hse, alpha=0.3, label="simulation, 95% band")
ax[0].plot(t, Hm, lw=1.5, label="simulation mean")
ax[0].plot(t, theory, "k--", lw=1.5, label=r"theory: $H_0(1-\frac{1}{2N})^t$")
ax[0].set_xlabel("generation $t$")
ax[0].set_ylabel("gene diversity $H_t$")
ax[0].set_title(f"Neutral, constant size (N={N}, L={L}, R={R} replicates)")
ax[0].legend()
ax[1].axhline(0, color="k", lw=0.8)
ax[1].axhline(2, color="r", ls=":", lw=0.8)
ax[1].axhline(-2, color="r", ls=":", lw=0.8)
ax[1].plot(t[1:], z[1:])
ax[1].set_xlabel("generation $t$")
ax[1].set_ylabel("(sim mean - theory) / SE")
ax[1].set_title("Residuals in standard errors")
fig.tight_layout()
fig.savefig(OUT + "fig1_validation.png", dpi=150)
plt.close(fig)

# extra validation: fixation probability and one-generation allele survival
Lf, Rf, Nf, p_f = 1000, 10, 20, 0.25
cf = np.tile([10, 30], (Lf, 1))
fixed = 0
for r in range(Rf):
    _, _, g = simulate([Nf] * 401, cf, 5000 + r)
    fixed += (g == 0).all(axis=(0, 2)).sum()
results["fixation_prob"] = {"p0": p_f, "sim": float(fixed / (Lf * Rf)),
                            "se": float(np.sqrt(p_f * (1 - p_f) / (Lf * Rf)))}
surv = {}
for Nb in (5, 10, 20):
    cs = np.tile([10, 190], (2000, 1))
    s = 0
    for r in range(10):
        _, _, g = simulate([100, Nb], cs, 9000 + r)
        s += (g == 0).any(axis=(0, 2)).sum()
    p = 0.05
    surv[Nb] = {"sim": float(s / 20000), "theory": float(1 - (1 - p) ** (2 * Nb))}
results["allele_survival_one_gen"] = surv

# ----- 2. bottleneck plot -----
K, Lb, Gb, Rb, kb = 200, 200, 60, 100, 10
cb = make_counts(Lb, K, kb, np.random.default_rng(777))
g_crash, t_hold = 10, 3
sz = bottleneck_sizes(K, Gb, g_crash, 10, t_hold)
Hb, Ab = run_reps(sz, cb, Rb, 20000)
Hc, Ac = run_reps([K] * (Gb + 1), cb, Rb, 30000)
Hb_m, Hb_se = mean_se(Hb / Hb[:, [0]])
Ab_m, Ab_se = mean_se(Ab / Ab[:, [0]])
Hc_m, _ = mean_se(Hc / Hc[:, [0]])
Ac_m, _ = mean_se(Ac / Ac[:, [0]])

sweep = [5, 10, 20, 50, 100]
fin_H, fin_A = [], []
for Nb in sweep:
    s2 = bottleneck_sizes(K, Gb, g_crash, Nb, t_hold)
    h, a = run_reps(s2, cb, Rb, 40000 + Nb)
    fin_H.append((h[:, -1] / h[:, 0]).mean())
    fin_A.append((a[:, -1] / a[:, 0]).mean())

i_low = g_crash + t_hold  # first generation after the hold
results["bottleneck"] = {
    "K": K, "Nb": 10, "t_hold": t_hold, "g_crash": g_crash, "L": Lb, "R": Rb,
    "alleles_initial_per_locus": float(Ab[0, 0] / Lb),
    "at_end_of_hold": {"H_retained": float(Hb_m[i_low - 1]), "alleles_retained": float(Ab_m[i_low - 1])},
    "final_gen60_bottleneck": {"H_retained": float(Hb_m[-1]), "alleles_retained": float(Ab_m[-1])},
    "final_gen60_control": {"H_retained": float(Hc_m[-1]), "alleles_retained": float(Ac_m[-1])},
    "sweep_Nb": sweep, "sweep_H": [float(x) for x in fin_H], "sweep_A": [float(x) for x in fin_A],
}

tt = np.arange(Gb + 1)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].step(tt, sz, where="post")
ax[0].set_xlabel("generation")
ax[0].set_ylabel("population size $N_t$")
ax[0].set_title(f"Demography: K={K}, crash to $N_b$=10 for {t_hold} gens")
ax[1].fill_between(tt, Hb_m - 1.96 * Hb_se, Hb_m + 1.96 * Hb_se, alpha=0.25, color="C0")
ax[1].fill_between(tt, Ab_m - 1.96 * Ab_se, Ab_m + 1.96 * Ab_se, alpha=0.25, color="C3")
ax[1].plot(tt, Hb_m, color="C0", label="heterozygosity retained")
ax[1].plot(tt, Ab_m, color="C3", label="alleles retained")
ax[1].plot(tt, Hc_m, "--", color="C0", alpha=0.7, label="H, no-bottleneck control")
ax[1].plot(tt, Ac_m, "--", color="C3", alpha=0.7, label="alleles, no-bottleneck control")
ax[1].axvspan(g_crash, g_crash + t_hold, color="gray", alpha=0.15)
ax[1].set_xlabel("generation")
ax[1].set_ylabel("fraction of initial value")
ax[1].set_title(f"Loss through the bottleneck (R={Rb})")
ax[1].legend(fontsize=8)
ax[2].plot(sweep, fin_H, "o-", color="C0", label="heterozygosity retained")
ax[2].plot(sweep, fin_A, "s-", color="C3", label="alleles retained")
ax[2].set_xscale("log")
ax[2].set_xlabel("bottleneck size $N_b$")
ax[2].set_ylabel("fraction retained at generation 60")
ax[2].set_title(f"Severity sweep (hold = {t_hold} gens)")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT + "fig2_bottleneck.png", dpi=150)
plt.close(fig)

# ----- 3. profiling -----
def profile(N, L, G, R=3, k=10):
    c = make_counts(L, N, k, np.random.default_rng(1))
    tm = {"parent selection": 0.0, "gamete bit draws (RNG)": 0.0,
          "genotype gather + copy": 0.0, "statistics": 0.0}
    t0 = time.perf_counter()
    for r in range(R):
        simulate([N] * (G + 1), c, r, timers=tm)
    total = time.perf_counter() - t0
    return tm, total / R, N * L * G * R / total


ref = dict(N=500, L=500, G=100)
tm, per_run, thr = profile(**ref)
step_total = sum(tm.values())
rows = [(name, v / 3, 100 * v / step_total) for name, v in tm.items()]
results["profile_reference"] = {
    **ref, "R_timed": 3, "seconds_per_replicate": per_run,
    "throughput_ind_loci_gens_per_s": thr,
    "stages": [{"stage": n, "seconds_per_replicate": s, "percent": p} for n, s, p in rows],
}

scal = []
for var, vals in (("N", [125, 250, 500, 1000, 2000]), ("L", [125, 250, 500, 1000, 2000])):
    for v in vals:
        cfg = dict(N=500, L=500, G=50)
        cfg[var] = v
        _, per, thr2 = profile(**cfg, R=2)
        scal.append({"vary": var, "value": v, "sec_per_replicate": per, "throughput": thr2})
for var in ("N", "L"):
    xs = np.array([r["value"] for r in scal if r["vary"] == var], float)
    ys = np.array([r["sec_per_replicate"] for r in scal if r["vary"] == var])
    results.setdefault("scaling_loglog_slope", {})[var] = float(np.polyfit(np.log(xs), np.log(ys), 1)[0])
results["scaling"] = scal

with open(OUT + "profile.csv", "w") as f:
    f.write("section,name,seconds_per_replicate,percent_or_throughput\n")
    for n, s, p in rows:
        f.write(f"stage,{n},{s:.5f},{p:.1f}\n")
    for r in scal:
        f.write(f"scaling_{r['vary']},{r['value']},{r['sec_per_replicate']:.5f},{r['throughput']:.0f}\n")

print(json.dumps(results, indent=2))