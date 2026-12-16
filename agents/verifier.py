"""
Verify AI-generated optimizations against the original baseline.

For exact-mode candidates:
- Preserve protected baseline definitions.
- Require any protected definitions included in a full-file candidate to be
  syntactically identical to baseline.py.
- Overlay only unprotected candidate names.
- Run scientific/exact checks and benchmark against the original baseline.
- Optionally benchmark incrementally against an accepted implementation.
"""

import ast
import importlib.util
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = PROJECT_ROOT / "baseline.py"
CONFIG = json.loads(
    (PROJECT_ROOT / "config.json").read_text(encoding="utf-8")
)

VERIFY_TIMEOUT = CONFIG["verification"]["timeout_seconds"]
REPETITIONS = CONFIG["optimization"]["benchmark_repetitions"]

PROTECTED = (
    "check_philox", "check_exact", "check_selection",
    "validate", "gate", "gate_H", "mean_se",
    "time_config", "make_counts", "run_reps",
    "bottleneck_sizes", "GOLDEN", "STAGES"
)


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASELINE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load baseline module: {BASELINE_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise

    return module


def _target_names(target):
    """Return names assigned by a top-level assignment target."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names = []
        for item in target.elts:
            names.extend(_target_names(item))
        return names
    return []


def _top_level_bindings(tree):
    """
    Map top-level function/class/assignment names to their defining AST node.
    Multi-name assignments map each assigned name to the same AST node.
    """
    bindings = {}

    for node in tree.body:
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            bindings[node.name] = node

        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name in _target_names(target):
                    bindings[name] = node

        elif isinstance(node, ast.AnnAssign):
            for name in _target_names(node.target):
                bindings[name] = node

    return bindings


def _validate_protected_definitions(candidate_source):
    """
    Full-file candidates may include protected definitions, but those
    definitions must be syntactically identical to baseline.py.
    """
    baseline_source = BASELINE_PATH.read_text(encoding="utf-8")
    baseline_tree = ast.parse(baseline_source, filename=str(BASELINE_PATH))
    candidate_tree = ast.parse(candidate_source)

    baseline_bindings = _top_level_bindings(baseline_tree)
    candidate_bindings = _top_level_bindings(candidate_tree)

    changed = []

    for name in PROTECTED:
        if name not in candidate_bindings:
            # Omitted protected names remain inherited from baseline.py.
            continue

        if name not in baseline_bindings:
            changed.append(name)
            continue

        baseline_ast = ast.dump(
            baseline_bindings[name],
            annotate_fields=True,
            include_attributes=False
        )
        candidate_ast = ast.dump(
            candidate_bindings[name],
            annotate_fields=True,
            include_attributes=False
        )

        if candidate_ast != baseline_ast:
            changed.append(name)

    if changed:
        raise AssertionError(
            f"candidate modifies protected baseline definitions: {changed}"
        )


def _apply_candidate(new, candidate_path):
    """Apply candidate code using the baseline module's global namespace."""
    candidate_path = Path(candidate_path).resolve()

    if not candidate_path.is_file():
        raise FileNotFoundError(
            f"Candidate file not found: {candidate_path}"
        )

    source = candidate_path.read_text(encoding="utf-8")

    # Check protected definitions before executing candidate code.
    _validate_protected_definitions(source)

    # Preserve the original protected objects.
    protected_before = {
        name: getattr(new, name)
        for name in PROTECTED
    }

    # Execute in the baseline module namespace.
    # Candidate functions can now access baseline helpers such as init_geno.
    exec(
        compile(source, str(candidate_path), "exec"),
        new.__dict__
    )

    # Restore protected objects, even if the candidate included
    # identical copies of their definitions.
    for name, value in protected_before.items():
        setattr(new, name, value)

    return new

def benchmark(ref, new):
    """Alternate baseline and candidate timings, then compare medians."""
    work = dict(N=500, L=500, G=100, R=2)
    modules = {"ref": ref, "new": new}
    runs = {"ref": [], "new": []}

    for i in range(REPETITIONS):
        order = ("ref", "new") if i % 2 == 0 else ("new", "ref")
        for name in order:
            runs[name].append(
                modules[name].time_config(**work, repeats=1)
            )

    sec = {
        name: [result["sec"] for result in results]
        for name, results in runs.items()
    }

    stages = {
        stage: float(np.median([
            result["stages"][stage] for result in runs["new"]
        ]))
        for stage in new.STAGES
    }

    base_stages = {
        stage: float(np.median([
            result["stages"][stage] for result in runs["ref"]
        ]))
        for stage in ref.STAGES
    }

    return {
        "baseline_stages": base_stages,
        "speedup_vs_baseline": float(
            np.median(sec["ref"]) / np.median(sec["new"])
        ),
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
        "workload": {"N": N, "L": L, "k": k, "G": G, "R": R},
        "baseline_seconds": runs["baseline"],
        "candidate_seconds": runs["candidate"],
        "baseline_median": baseline_median,
        "candidate_median": candidate_median,
        "speedup_vs_baseline": baseline_median / candidate_median
    }


def verify_statistical(path):
    """Compare neutral allele-count simulation against the individual model."""
    ref, new = load("ref_stat"), load("new_stat")
    candidate_path = Path(path).resolve()

    if not candidate_path.is_file():
        raise FileNotFoundError(
            f"Candidate file not found: {candidate_path}"
        )

    source = candidate_path.read_text(encoding="utf-8")
    exec(compile(source, str(candidate_path), "exec"), new.__dict__)

    assert hasattr(new, "simulate_neutral_counts"), (
        "Candidate must define simulate_neutral_counts"
    )

    N, L, k, G, R = 40, 100, 5, 40, 200
    counts = ref.make_counts(L, N, k, np.random.default_rng(12345))
    sizes = ref.bottleneck_sizes(N, G, 8, 8, 3)

    reference = [
        ref.simulate(sizes, counts, r, exp=314)[:2]
        for r in range(R)
    ]
    H_ref = np.array([x[0] for x in reference])
    A_ref = np.array([x[1] for x in reference])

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

    totals = histories.sum(axis=3)
    expected_totals = 2 * np.asarray(sizes)[None, :, None]
    assert np.array_equal(
        totals, np.broadcast_to(expected_totals, totals.shape)
    ), "Incorrect gene-copy totals"

    frequencies = histories / (
        2 * np.asarray(sizes)[None, :, None, None]
    )
    calculated_H = (
        1 - (frequencies ** 2).sum(axis=3)
    ).mean(axis=2)
    calculated_A = (histories > 0).sum(axis=(2, 3))

    assert np.allclose(
        H_new, calculated_H
    ), "Candidate H does not match history"
    assert np.array_equal(
        A_new, calculated_A
    ), "Candidate A does not match history"

    def compare_means(a, b):
        ma, mb = a.mean(axis=0), b.mean(axis=0)
        sea = a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
        seb = b.std(axis=0, ddof=1) / np.sqrt(b.shape[0])
        return (mb - ma) / np.maximum(
            np.sqrt(sea**2 + seb**2), 1e-12
        )

    z_H = compare_means(H_ref, H_new)
    z_A = compare_means(A_ref, A_new)
    max_z_H = float(np.max(np.abs(z_H[1:])))
    max_z_A = float(np.max(np.abs(z_A[1:])))

    assert max_z_H < 4.0, (
        f"H mean comparison failed: max |z|={max_z_H:.2f}"
    )
    assert max_z_A < 4.0, (
        f"A mean comparison failed: max |z|={max_z_A:.2f}"
    )

    theory = H_ref.mean(axis=0)[0] * np.cumprod(
        [1.0] + [1 - 1 / (2 * n) for n in sizes[1:]]
    )

    def theory_z(H):
        mean = H.mean(axis=0)
        se = H.std(axis=0, ddof=1) / np.sqrt(H.shape[0])
        return (
            mean[1:] - theory[1:]
        ) / np.maximum(se[1:], 1e-12)

    theory_ref_z = theory_z(H_ref)
    theory_new_z = theory_z(H_new)
    max_theory_ref_z = float(np.max(np.abs(theory_ref_z)))
    max_theory_new_z = float(np.max(np.abs(theory_new_z)))

    assert max_theory_ref_z < 4.0, (
        "Reference failed theoretical H check"
    )
    assert max_theory_new_z < 4.0, (
        "Candidate failed theoretical H check"
    )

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
    print(
        "Final-generation H variance ratio: "
        f"{var_H_ratio[-1]:.3f}"
    )
    print(
        "Final-generation A variance ratio: "
        f"{var_A_ratio[-1]:.3f}"
    )

    benchmark_result = benchmark_statistical(ref, new)
    result["benchmark"] = benchmark_result
    result["speedup_vs_baseline"] = (
        benchmark_result["speedup_vs_baseline"]
    )

    print(
        f"Benchmark speedup: "
        f"{result['speedup_vs_baseline']:.3f}x"
    )

    return result


def verify(path, accepted_path=None):
    ref, new = load("ref"), load("new")
    candidate_path = Path(path).resolve()

    _apply_candidate(new, candidate_path)

    assert Path(new.GOLDEN).exists(), "golden reference missing"

    new.check_philox()
    new.check_exact()
    new.check_selection()

    # Larger exact comparison, with selection and a bottleneck.
    counts = ref.make_counts(
        200, 200, 10, np.random.default_rng(5)
    )
    delc = np.tile([360, 40], (50, 1))
    sizes = ref.bottleneck_sizes(200, 40, 10, 10, 3)

    for rep in (0, 7):
        a = ref.simulate(
            sizes, counts, rep, 42, s=0.05, del_counts=delc
        )
        b = new.simulate(
            sizes, counts, rep, 42, s=0.05, del_counts=delc
        )

        for name, x, y in zip(("H", "A", "Q", "geno"), a, b):
            if not np.array_equal(x, y):
                mismatch = {
                    "name": name,
                    "reference_dtype": str(x.dtype),
                    "candidate_dtype": str(y.dtype),
                    "reference_shape": list(x.shape),
                    "candidate_shape": list(y.shape)
                }

                if x.shape == y.shape and x.size > 0:
                    indices = np.argwhere(x != y)
                    mismatch["differing_elements"] = int(len(indices))

                    if np.issubdtype(x.dtype, np.number):
                        mismatch["max_absolute_difference"] = float(
                            np.max(np.abs(
                                x.astype(np.float64) -
                                y.astype(np.float64)
                            ))
                        )

                    if len(indices):
                        idx = tuple(indices[0])
                        mismatch["first_index"] = list(idx)
                        mismatch["reference_value"] = float(x[idx])
                        mismatch["candidate_value"] = float(y[idx])

                raise AssertionError(
                    f"Exact mismatch in {name}: "
                    f"{json.dumps(mismatch)}"
                )

    result = {"passed": True, **benchmark(ref, new)}

    if accepted_path is not None:
        accepted_path = Path(accepted_path).resolve()

        if not accepted_path.is_file():
            raise FileNotFoundError(
                f"Accepted implementation not found: {accepted_path}"
            )

        accepted = load("accepted_numba_001")
        _apply_candidate(accepted, accepted_path)

        incremental = benchmark(accepted, new)
        result["speedup_vs_accepted_numba_001"] = (
            incremental["speedup_vs_baseline"]
        )
        result["accepted_numba_001_seconds"] = (
            incremental["baseline_seconds"]
        )
        result["candidate_seconds_vs_accepted"] = (
            incremental["candidate_seconds"]
        )

    return result


def _write_benchmark_result(result, candidate_path, suffix=""):
    if not result.get("passed"):
        return

    folder = PROJECT_ROOT / "outputs" / "benchmarks"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / (
        Path(candidate_path).stem + suffix + ".json"
    )
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


def _run_worker(candidate_path, accepted_path=None):
    try:
        result = verify(candidate_path, accepted_path)
    except Exception as exc:
        result = {
            "passed": False,
            "reason": repr(exc),
            "traceback": traceback.format_exc()
        }

    if result.get("passed"):
        _write_benchmark_result(result, candidate_path)

    print("RESULT " + json.dumps(result))
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--stat-worker":
        try:
            result = verify_statistical(sys.argv[2])
        except Exception as exc:
            result = {
                "passed": False,
                "reason": repr(exc),
                "traceback": traceback.format_exc()
            }

        if result.get("passed"):
            _write_benchmark_result(
                result, sys.argv[2], suffix="_statistical"
            )

        print("RESULT " + json.dumps(result))

    elif sys.argv[1:2] == ["--worker"] and len(sys.argv) in (3, 4):
        _run_worker(
            sys.argv[2],
            sys.argv[3] if len(sys.argv) == 4 else None
        )

    elif len(sys.argv) in (2, 3):
        candidate = Path(sys.argv[1]).resolve()
        accepted = (
            Path(sys.argv[2]).resolve()
            if len(sys.argv) == 3 else None
        )

        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(candidate)
        ]
        if accepted is not None:
            command.append(str(accepted))

        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=VERIFY_TIMEOUT
            )

            if process.stdout:
                print(process.stdout.strip())

            if process.returncode != 0:
                print("Worker exited with code:", process.returncode)
                if process.stderr:
                    print("Worker stderr:")
                    print(process.stderr)

        except subprocess.TimeoutExpired:
            print("RESULT " + json.dumps({
                "passed": False,
                "reason": (
                    f"Verification timed out after "
                    f"{VERIFY_TIMEOUT} seconds"
                )
            }))

    else:
        print(
            "Usage: python agents/verifier.py "
            "CANDIDATE.py [ACCEPTED.py]"
        )
        sys.exit(2)
