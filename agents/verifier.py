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

VERIFY_TIMEOUT = 60  # seconds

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

    work = dict(N=500, L=500, G=100, R=2)
    t_ref, t_new = ref.time_config(**work), new.time_config(**work)
    return {"passed": True, "speedup_vs_baseline": t_ref["sec"] / t_new["sec"],
            "stages": t_new["stages"]}

if __name__ == "__main__":

    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        try:
            result = verify(sys.argv[2])
        except Exception as e:
            result = {
                "passed": False,
                "reason": repr(e)
            }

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
            print(json.dumps({
                "passed": False,
                "reason": f"Verification timed out after {VERIFY_TIMEOUT} seconds"
            }))