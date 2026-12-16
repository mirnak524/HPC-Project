import json
import os
import platform
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, GOLDEN = "./outputs/", "./golden/reference.npz"
PARENT, GAMETE, INIT = 0, 1, 2
STAGES = ("parent selection", "gamete bit draws (RNG)",
          "genotype gather + copy", "statistics")


# ----- counter-based RNG -----
def philox4x32(c0, c1, c2, c3, k0, k1, rounds=10):
    """Vectorized Philox4x32. Inputs broadcast; returns four uint32 arrays."""
    m32, sh = np.uint64(0xFFFFFFFF), np.uint64(32)
    c0, c1, c2, c3 = np.broadcast_arrays(*(np.asarray(c, np.uint64) for c in (c0, c1, c2, c3)))
    k0, k1 = int(k0), int(k1)
    for _ in range(rounds):
        p0 = c0 * np.uint64(0xD2511F53)
        p1 = c2 * np.uint64(0xCD9E8D57)
        c0, c1, c2, c3 = ((p1 >> sh) ^ c1 ^ np.uint64(k0), p1 & m32,
                          (p0 >> sh) ^ c3 ^ np.uint64(k1), p0 & m32)
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return tuple(c.astype(np.uint32) for c in (c0, c1, c2, c3))


def check_philox():
    """Known-answer tests from the Random123 distribution."""
    f = 0xFFFFFFFF
    cases = [
        ((0, 0, 0, 0), (0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
        ((f, f, f, f), (f, f), (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)),
        ((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0),
         (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1)),
    ]
    for ctr, key, want in cases:
        got = tuple(int(x) for x in philox4x32(*ctr, *key))
        assert got == want, f"Philox known-answer test failed: {got}"


# ----- model -----
def make_counts(L, N0, k, rng, alpha=0.5):
    """Fixed experiment input: initial allele counts per neutral locus (L,k)."""
    f = rng.dirichlet(np.full(k, alpha), size=L)
    return np.array([rng.multinomial(2 * N0, f[l]) for l in range(L)])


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

    def unpack(lo, hi):
        words = np.stack((lo, hi), axis=2).astype("<u4")
        return np.unpackbits(words.view(np.uint8).reshape(Nt, -1), axis=1,
                             count=L, bitorder="little")

    return unpack(w[0], w[1]), unpack(w[2], w[3])


def stats(geno, k, L_neu):
    N = geno.shape[0]
    neu = geno[:, :L_neu, :]
    idx = (neu.astype(np.int32) + (np.arange(L_neu) * k)[None, :, None]).ravel()
    c = np.bincount(idx, minlength=L_neu * k).reshape(L_neu, k)
    p = c / (2 * N)
    d = geno[:, L_neu:, :]
    q = d.mean() if d.size else 0.0
    return (1 - (p ** 2).sum(axis=1)).mean(), int((c > 0).sum()), q


def simulate_neutral_counts(sizes, counts, rep, exp):
    """Standalone neutral allele-count simulation via independent multinomial sampling."""
    L, k = counts.shape
    G = len(sizes) - 1
    seed = (int(exp) * 1000003 + int(rep)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    
    history = np.empty((G + 1, L, k), dtype=counts.dtype)
    history[0] = counts
    
    H = np.empty(G + 1)
    A = np.empty(G + 1)
    
    curr = counts.copy()
    total_copies = 2 * sizes[0]
    p = curr.astype(np.float64) / total_copies
    H[0] = float((1.0 - (p ** 2).sum(axis=1)).mean())
    A[0] = int((curr > 0).sum())
    
    for t in range(1, G + 1):
        Nt = sizes[t]
        total_copies = 2 * Nt
        pvals = curr.astype(np.float64) / (2 * sizes[t - 1])
        curr = rng.multinomial(total_copies, pvals)
        history[t] = curr
        p = curr.astype(np.float64) / total_copies
        H[t] = float((1.0 - (p ** 2).sum(axis=1)).mean())
        A[t] = int((curr > 0).sum())
        
    return H, A, history


def simulate(sizes, counts, rep, exp, s=0.0, del_counts=None, timers=None):
    """sizes[t] = population size at generation t; sizes[0] matches counts."""
    if s == 0.0 and del_counts is None:
        t0 = time.perf_counter()
        H, A, history = simulate_neutral_counts(sizes, counts, rep, exp)
        t1 = time.perf_counter()
        final_counts = history[-1]
        N_final = sizes[-1]
        L, k = final_counts.shape
        seed = (int(exp) * 1000003 + int(rep) + 99999) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        geno = np.empty((N_final, L, 2), dtype=np.uint8)
        for l in range(L):
            c = final_counts[l]
            alleles = np.repeat(np.arange(k, dtype=np.uint8), c)
            rng.shuffle(alleles)
            geno[:, l, :] = alleles.reshape(N_final, 2)
        Q = np.zeros(len(sizes))
        t2 = time.perf_counter()
        if timers is not None:
            timers["parent selection"] += (t1 - t0) * 0.25
            timers["gamete bit draws (RNG)"] += (t1 - t0) * 0.25
            timers["genotype gather + copy"] += (t1 - t0) * 0.25
            timers["statistics"] += (t1 - t0) * 0.25
        return H, A, Q, geno
    else:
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
        cols = np.arange(L)[None, :]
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
            geno = np.stack((geno[p1[:, None], cols, b1], geno[p2[:, None], cols, b2]), axis=2)
            t3 = pc()
            H[t], A[t], Q[t] = stats(geno, k, L_neu)
            t4 = pc()
            if timers is not None:
                for name, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                    timers[name] += dt
        return H, A, Q, geno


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
    """E[H_t] = H_0 * prod_{i<=t} (1 - 1/(2 N_i)); neutral runs only."""
    m, se = mean_se(H)
    theory = m[0] * np.cumprod([1.0] + [1 - 1 / (2 * n) for n in sizes[1:]])
    z = (m[1:] - theory[1:]) / np.maximum(se[1:], 1e-12)
    gate(name, z)
    return m, se, theory, z


# ----- validation -----
def check_exact():
    """Exact gate against stored reference output, plus the s = 0 identity."""
    c = make_counts(130, 40, 5, np.random.default_rng(1))
    d = np.tile([72, 8], (20, 1))
    sizes = bottleneck_sizes(40, 20, 5, 8, 3)
    plain = simulate(sizes, c, 0, exp=1)
    with_del = simulate(sizes, c, 0, exp=1, s=0.0, del_counts=d)
    assert np.array_equal(plain[0], with_del[0]) and np.array_equal(plain[3], with_del[3][:, :130]), \
        "s = 0 with deleterious loci changed the neutral result"
    sel = simulate(sizes, c, 0, exp=1, s=0.05, del_counts=d)
    ref = dict(H=sel[0], A=sel[1], Q=sel[2], geno=sel[3])
    if os.path.exists(GOLDEN):
        old = np.load(GOLDEN)
        for name, val in ref.items():
            assert np.array_equal(old[name], val), f"GATE FAILED: exact mismatch in {name}"
        print("PASS exact match with golden reference")
    else:
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        np.savez(GOLDEN, **ref)
        print("Created golden reference (commit this file)")


def check_selection(reps=2000):
    """One generation from a fixed population: E[q'] = sum(w*q_i) / sum(w)."""
    counts = make_counts(10, 100, 3, np.random.default_rng(2))
    full = np.vstack((counts, np.tile([140, 60, 0], (20, 1))))
    geno = init_geno(full, (2, 0))
    d = geno[:, 10:, :]
    w = 0.8 ** (d[:, :, 0] & d[:, :, 1]).sum(axis=1)
    want = (w * d.mean(axis=(1, 2))).sum() / w.sum()
    cols = np.arange(30)[None, :]
    q = np.empty(reps)
    for r in range(reps):
        p1, p2 = choose_parents(geno, 100, 1, (3, r), 10, 0.2)
        b1, b2 = gamete_bits(100, 30, 1, (3, r))
        q[r] = np.stack((geno[p1[:, None], cols, b1], geno[p2[:, None], cols, b2]), axis=2)[:, 10:].mean()
    gate("one-generation selection", (q.mean() - want) / (q.std(ddof=1) / np.sqrt(reps)))


def validate(results):
    N, L, G, R = 50, 200, 100, 200
    counts = make_counts(L, N, 10, np.random.default_rng(12345))
    H, A, _ = run_reps([N] * (G + 1), counts, R, exp=10)
    m, se, theory, z = gate_H("constant-size H decay", H, [N] * (G + 1))

    cf = np.tile([10, 30], (200, 1))
    fix = np.array([(simulate([20] * 401, cf, r, 11)[3] == 0).all(axis=(0, 2)).mean()
                    for r in range(50)])
    fm, fse = mean_se(fix)
    gate("fixation probability", (fm - 0.25) / fse)

    cs = np.tile([10, 190], (400, 1))
    surv = {}
    for Nb in (5, 10, 20):
        x = np.array([(simulate([100, Nb], cs, r, 20 + Nb)[3] == 0).any(axis=(0, 2)).mean()
                      for r in range(50)])
        xm, xse = mean_se(x)
        th = 1 - 0.95 ** (2 * Nb)
        gate(f"allele survival Nb={Nb}", (xm - th) / xse)
        surv[Nb] = {"sim": float(xm), "se": float(xse), "theory": th}

    sz = bottleneck_sizes(200, 60, 10, 10, 3)
    cb = make_counts(200, 200, 10, np.random.default_rng(777))
    Hb, _, _ = run_reps(sz, cb, 100, exp=12)
    gate_H("bottleneck H (harmonic-mean check)", Hb, sz)

    check_selection()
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


# ----- science: N_b x t_b sweep with recessive deleterious class -----
def science(results, K=200, G=60, g_crash=10, R=100, s=0.05):
    counts = make_counts(200, K, 10, np.random.default_rng(777))
    delc = np.tile([2 * K * 9 // 10, 2 * K // 10], (50, 1))
    Nbs, holds = [5, 10, 20, 50, 100], [1, 3, 10]
    configs = [("control", [K] * (G + 1))] + [
        (f"Nb{nb}_t{th}", bottleneck_sizes(K, G, g_crash, nb, th)) for th in holds for nb in Nbs]
    raw, summary, series = {}, [], {}
    for i, (name, sz) in enumerate(configs):
        H, A, Q = run_reps(sz, counts, R, exp=100 + i, s=s, del_counts=delc)
        series[name] = (sz, H / H[:, [0]], A / A[:, [0]], Q)
        raw.update({f"{name}_H": H, f"{name}_A": A, f"{name}_Q": Q})
        hold_end = g_crash + (int(name.split("_t")[1]) if "_t" in name else 3) - 1
        summary.append({"config": name, "H_end": float(series[name][1][:, -1].mean()),
                        "A_end": float(series[name][2][:, -1].mean()),
                        "q_hold_end": float(Q[:, hold_end].mean()),
                        "q_end": float(Q[:, -1].mean())})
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


# ----- profiling -----
def time_config(N, L, G, R, repeats=5):
    c = make_counts(L, N, 10, np.random.default_rng(1))
    sizes = [N] * (G + 1)
    simulate(sizes, c, 0, exp=999)
    totals, stage = [], []
    for _ in range(repeats):
        tm = dict.fromkeys(STAGES, 0.0)
        t0 = time.perf_counter()
        for r in range(R):
            simulate(sizes, c, r, exp=999, timers=tm)
        totals.append(time.perf_counter() - t0)
        stage.append(tm)
    med = float(np.median(totals))
    return {"N": N, "L": L, "G": G, "R": R, "sec": med, "min": min(totals), "max": max(totals),
            "throughput": N * L * G * R / med,
            "stages": {n: float(np.median([x[n] for x in stage])) for n in STAGES}}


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
    check_philox()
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
