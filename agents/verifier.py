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

    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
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