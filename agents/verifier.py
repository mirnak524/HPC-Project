"""
Tests the AI generated optimization against the original baseline. Checks that 
protected functions are unchanged, runs scientific correctness tests, compares
simulation outputs exactly, and benchmarks execution time to find speedup
"""

import importlib.util
import json
import sys
import subprocess
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = PROJECT_ROOT / "baseline.py"
CONFIG = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))

VERIFY_TIMEOUT = CONFIG["verification"]["timeout_seconds"]
REPETITIONS = CONFIG["optimization"]["benchmark_repetitions"]

PROTECTED = (
    "check_philox", "check_exact", "check_selection",
    "validate", "gate", "gate_H", "mean_se",
    "time_config", "make_counts", "run_reps",
    "bottleneck_sizes", "GOLDEN", "STAGES"
)

def load(name):
    spec = importlib.util.spec_from_file_location(
        name, BASELINE_PATH
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load baseline.py")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def benchmark(ref, new):
    """Alternate baseline and candidate timings, then compare medians."""
    work = dict(N=500, L=500, G=100, R=2)
    modules = {"ref": ref, "new": new}
    runs = {"ref": [], "new": []}

    for i in range(REPETITIONS):
        # swap who goes first so slow drift affects both sides
        order = ("ref", "new") if i % 2 == 0 else ("new", "ref")
        for name in order:
            runs[name].append(modules[name].time_config(**work, repeats=1))

    sec = {n: [r["sec"] for r in rs] for n, rs in runs.items()}
    stages = {s: float(np.median([r["stages"][s] for r in runs["new"]]))
              for s in new.STAGES}

    base_stages = {s: float(np.median([r["stages"][s] for r in runs["ref"]]))
                   for s in ref.STAGES}

    return {
        "baseline_stages": base_stages,
        "speedup_vs_baseline": float(np.median(sec["ref"]) / np.median(sec["new"])),
        "baseline_seconds": sec["ref"],
        "candidate_seconds": sec["new"],
        "stages": stages
    }

def benchmark_statistical(ref, new):
    """Benchmark individual-based versus allele-count simulation."""

    import time

    N, L, k, G, R = 500, 500, 10, 100, 2

    counts = ref.make_counts(
        L, N, k, np.random.default_rng(54321)
    )

    sizes = np.full(G + 1, N, dtype=int)

    runs = {"baseline": [], "candidate": []}

    for i in range(REPETITIONS):

        order = (
            ("baseline", "candidate")
            if i % 2 == 0
            else ("candidate", "baseline")
        )

        for name in order:
            start = time.perf_counter()

            if name == "baseline":
                for rep in range(R):
                    ref.simulate(sizes, counts, rep, exp=314)
            else:
                for rep in range(R):
                    new.simulate_neutral_counts(
                        sizes, counts, rep, exp=314
                    )

            runs[name].append(time.perf_counter() - start)

    baseline_median = float(np.median(runs["baseline"]))
    candidate_median = float(np.median(runs["candidate"]))

    return {
        "workload": {
            "N": N, "L": L, "k": k, "G": G, "R": R
        },
        "baseline_seconds": runs["baseline"],
        "candidate_seconds": runs["candidate"],
        "baseline_median": baseline_median,
        "candidate_median": candidate_median,
        "speedup_vs_baseline": (
            baseline_median / candidate_median
        )
    }

def verify_statistical(path):
    """Compare neutral allele-count simulation against the individual model."""
    ref, new = load("ref_stat"), load("new_stat")
    candidate_path = Path(path).resolve()

    if not candidate_path.is_file():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")

    source = candidate_path.read_text(encoding="utf-8")
    exec(compile(source, str(candidate_path), "exec"), new.__dict__)

    assert hasattr(new, "simulate_neutral_counts"), (
        "Candidate must define simulate_neutral_counts"
    )

    # Pilot workload: neutral population with a bottleneck.
    N, L, k, G, R = 40, 100, 5, 40, 200
    counts = ref.make_counts(L, N, k, np.random.default_rng(12345))
    sizes = ref.bottleneck_sizes(N, G, 8, 8, 3)

    # Individual-based reference.
    reference = [
        ref.simulate(sizes, counts, r, exp=314)[:2]
        for r in range(R)
    ]
    H_ref = np.array([x[0] for x in reference])
    A_ref = np.array([x[1] for x in reference])

    # New allele-count implementation.
    candidate = [
        new.simulate_neutral_counts(sizes, counts, r, exp=314)
        for r in range(R)
    ]
    H_new = np.array([x[0] for x in candidate])
    A_new = np.array([x[1] for x in candidate])
    histories = np.array([x[2] for x in candidate])

    expected_shape = (R, G + 1, L, k)
    assert histories.shape == expected_shape, (
        f"Wrong history shape: {histories.shape}, expected {expected_shape}"
    )

    # Every locus must contain exactly 2*N_t gene copies.
    totals = histories.sum(axis=3)
    expected_totals = 2 * np.asarray(sizes)[None, :, None]
    assert np.array_equal(
        totals, np.broadcast_to(expected_totals, totals.shape)
    ), "Incorrect gene-copy totals"

    # Independently recompute H and A from the returned allele counts.
    frequencies = histories / (2 * np.asarray(sizes)[None, :, None, None])
    calculated_H = (1 - (frequencies ** 2).sum(axis=3)).mean(axis=2)
    calculated_A = (histories > 0).sum(axis=(2, 3))

    assert np.allclose(H_new, calculated_H), "Candidate H does not match history"
    assert np.array_equal(A_new, calculated_A), "Candidate A does not match history"

    def compare_means(a, b):
        """Compare independent replicate means using their combined SE."""
        ma, mb = a.mean(axis=0), b.mean(axis=0)
        sea = a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
        seb = b.std(axis=0, ddof=1) / np.sqrt(b.shape[0])
        z = (mb - ma) / np.maximum(np.sqrt(sea**2 + seb**2), 1e-12)
        return z

    z_H = compare_means(H_ref, H_new)
    z_A = compare_means(A_ref, A_new)

    max_z_H = float(np.max(np.abs(z_H[1:])))
    max_z_A = float(np.max(np.abs(z_A[1:])))

    assert max_z_H < 4.0, f"H mean comparison failed: max |z|={max_z_H:.2f}"
    assert max_z_A < 4.0, f"A mean comparison failed: max |z|={max_z_A:.2f}"

    # Check theoretical neutral heterozygosity decay for both implementations.
    theory = H_ref.mean(axis=0)[0] * np.cumprod(
        [1.0] + [1 - 1 / (2 * n) for n in sizes[1:]]
    )

    def theory_z(H):
        mean = H.mean(axis=0)
        se = H.std(axis=0, ddof=1) / np.sqrt(H.shape[0])
        return (mean[1:] - theory[1:]) / np.maximum(se[1:], 1e-12)

    theory_ref_z = theory_z(H_ref)
    theory_new_z = theory_z(H_new)

    max_theory_ref_z = float(np.max(np.abs(theory_ref_z)))
    max_theory_new_z = float(np.max(np.abs(theory_new_z)))

    assert max_theory_ref_z < 4.0, "Reference failed theoretical H check"
    assert max_theory_new_z < 4.0, "Candidate failed theoretical H check"

    # Report variance ratios at every generation; do not impose a threshold yet.
    var_H_ratio = (
        H_new.var(axis=0, ddof=1) /
        np.maximum(H_ref.var(axis=0, ddof=1), 1e-15)
    )
    var_A_ratio = (
        A_new.var(axis=0, ddof=1) /
        np.maximum(A_ref.var(axis=0, ddof=1), 1e-15)
    )

    result = {
        "passed": True,
        "replicates": R,
        "workload": {"N": N, "L": L, "k": k, "G": G},
        "max_abs_z": {
            "H_mean": max_z_H,
            "A_mean": max_z_A,
            "H_theory_reference": max_theory_ref_z,
            "H_theory_candidate": max_theory_new_z
        },
        "variance_ratio": {
            "H_by_generation": var_H_ratio.tolist(),
            "A_by_generation": var_A_ratio.tolist()
        }
    }

    print("PASS statistical comparison: mean H and A")
    print("PASS theoretical heterozygosity checks")
    print("PASS allele-count totals and history consistency")
    print(f"Maximum |z|: H={max_z_H:.2f}, A={max_z_A:.2f}")
    print(f"Final-generation H variance ratio: {var_H_ratio[-1]:.3f}")
    print(f"Final-generation A variance ratio: {var_A_ratio[-1]:.3f}")

    benchmark = benchmark_statistical(ref, new)
    result["benchmark"] = benchmark
    result["speedup_vs_baseline"] = benchmark["speedup_vs_baseline"]

    print(
        f"Benchmark speedup: "
        f"{result['speedup_vs_baseline']:.3f}x"
    )

    return result


def verify(path):
    ref, new = load("ref"), load("new")
    before = {n: getattr(new, n) for n in PROTECTED}
    candidate_path = Path(path).resolve()

    if not candidate_path.is_file():
        raise FileNotFoundError(
            f"Candidate file not found: {candidate_path}"
        )

    source = candidate_path.read_text(encoding="utf-8")

    exec(
        compile(source, str(candidate_path), "exec"),
        new.__dict__
    )

    assert all(getattr(new, n) is before[n] for n in PROTECTED), "protected name changed"
    assert Path(new.GOLDEN).exists(), "golden reference missing"

    new.check_philox()
    new.check_exact()
    new.check_selection()

    # larger exact comparison, with selection and a bottleneck
    counts = ref.make_counts(200, 200, 10, np.random.default_rng(5))
    delc = np.tile([360, 40], (50, 1))
    sizes = ref.bottleneck_sizes(200, 40, 10, 10, 3)
    for rep in (0, 7):
        a = ref.simulate(sizes, counts, rep, 42, s=0.05, del_counts=delc)
        b = new.simulate(sizes, counts, rep, 42, s=0.05, del_counts=delc)
        for name, x, y in zip(("H", "A", "Q", "geno"), a, b):
            assert np.array_equal(x, y), f"exact mismatch in {name}"

    return {"passed": True, **benchmark(ref, new)}


if __name__ == "__main__":

    if len(sys.argv) == 3 and sys.argv[1] == "--stat-worker":
        try:
            result = verify_statistical(sys.argv[2])
        except Exception as e:
            result = {
                "passed": False,
                "reason": repr(e)
            }

        if result["passed"]:
            folder = PROJECT_ROOT / "outputs" / "benchmarks"
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / (Path(sys.argv[2]).stem + "_statistical.json")
            out.write_text(json.dumps(result), encoding="utf-8")

        print("RESULT " + json.dumps(result))

    elif len(sys.argv) == 3 and sys.argv[1] == "--worker":
        try:
            result = verify(sys.argv[2])
        except Exception as e:
            result = {
                "passed": False,
                "reason": repr(e)
            }

        if result["passed"]:
            folder = PROJECT_ROOT / "outputs" / "benchmarks"
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / (Path(sys.argv[2]).stem + ".json")
            out.write_text(json.dumps(result), encoding="utf-8")

        print("RESULT " + json.dumps(result))

    else:
        candidate = sys.argv[1]

        try:
            process = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(Path(candidate).resolve())
                ],
                capture_output=True,
                text=True,
                timeout=VERIFY_TIMEOUT
            )

            print(process.stdout.strip())

            if process.returncode != 0:
                print("Worker exited with code:", process.returncode)
                if process.stderr:
                    print(process.stderr)

        except subprocess.TimeoutExpired:
            print("RESULT " + json.dumps({
                "passed": False,
                "reason": f"Verification timed out after {VERIFY_TIMEOUT} seconds"
            }))
