
"""AI-assisted optimization loop: proposer -> critic -> verifier."""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import status

from agents.proposer import propose
from agents.critic import critique


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

LOG = ROOT / "experiments" / "log.jsonl"
HISTORY = ROOT / "experiments" / "history.jsonl"
BASELINE = ROOT / "baseline.py"
PROFILE = ROOT / "outputs" / "profile.csv"

ACCEPTED_NUMBA = ROOT / "experiments" / "accepted" / "numba_012.py"

VERIFY_TIMEOUT = CONFIG["verification"]["timeout_seconds"] + 15


def read_jsonl(path):
    if not path.exists():
        return []

    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            # Ignore an incomplete final line.
            continue
    return rows


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def verify_candidate(candidate_path, stage="numpy"):
    candidate_path = Path(candidate_path).resolve()
    verifier = ROOT / "agents" / "verifier.py"

    if stage == "algorithmic":
        command = [
            sys.executable,
            str(verifier),
            "--stat-worker",
            str(candidate_path)
        ]

    elif stage == "numba":
        if not ACCEPTED_NUMBA.exists():
            raise FileNotFoundError(
                f"Accepted Numba implementation not found: {ACCEPTED_NUMBA}"
            )

        # Keep the accepted Numba reference as the comparison target.
        command = [
            sys.executable,
            str(verifier),
            str(candidate_path),
            str(ACCEPTED_NUMBA)
        ]

    else:
        command = [
            sys.executable,
            str(verifier),
            str(candidate_path)
        ]

    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=VERIFY_TIMEOUT
    )

    for line in completed.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])

    return {
        "passed": False,
        "reason": "Verifier did not return a RESULT line",
        "returncode": completed.returncode,
        "stdout": completed.stdout[-2000:],
        "stderr": completed.stderr[-2000:]
    }


def get_speedup(result, stage):
    """Return the relevant measured speedup without assuming one key name."""
    if not isinstance(result, dict):
        return 0.0

    if stage == "numba":
        keys = (
            "speedup_vs_accepted_numba_001",
            "speedup_vs_accepted",
            "speedup_vs_baseline"
        )
    else:
        keys = ("speedup_vs_baseline",)

    for key in keys:
        value = result.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass

    return 0.0


def next_experiment_id(stage, existing):
    numbers = []

    for record in existing:
        if record.get("stage") != stage:
            continue

        experiment_id = str(record.get("experiment_id", ""))
        suffix = experiment_id.rsplit("_", 1)[-1]

        if suffix.isdigit():
            numbers.append(int(suffix))

    return f"{stage}_{max(numbers, default=0) + 1:03d}"


def run(stage="numpy", target=None, max_attempts=None):
    if stage not in ("numpy", "algorithmic", "numba"):
        raise ValueError(f"Unsupported stage: {stage}")

    stage_config = CONFIG["stages"][stage]

    if not stage_config["enabled"]:
        raise ValueError(f"Stage {stage!r} is disabled.")

    if target is None:
        target = {
            "algorithmic": "neutral allele-count simulation",
            "numpy": "statistics (stats function)",
            "numba": "compiled and multicore CPU optimization"
        }[stage]

    if stage == "numba" and not ACCEPTED_NUMBA.exists():
        raise FileNotFoundError(
            f"Accepted Numba implementation not found: {ACCEPTED_NUMBA}"
        )

    optimization = CONFIG["optimization"]
    budget = int(optimization["max_proposals_per_stage"])
    minimum_speedup = float(optimization["minimum_speedup"])

    existing = read_jsonl(LOG)

    # API/infrastructure errors do not consume proposal budget.
    stage_count = sum(
        record.get("stage") == stage
        and record.get("decision") not in ("ERROR", "API_ERROR")
        for record in existing
    )

    remaining_budget = max(0, budget - stage_count)

    if remaining_budget <= 0:
        print(f"Proposal budget exhausted for stage: {stage}")
        return

    # Optional cap for rehearsals and controlled demonstrations.
    attempts_to_run = remaining_budget
    if max_attempts is not None:
        attempts_to_run = min(remaining_budget, max(1, int(max_attempts)))

    baseline_code = BASELINE.read_text(encoding="utf-8")
    profile_data = PROFILE.read_text(encoding="utf-8")

    if stage == "numba":
        critic_reference_code = ACCEPTED_NUMBA.read_text(encoding="utf-8")
    else:
        critic_reference_code = baseline_code

    print(f"Stage: {stage}")
    print(f"Target: {target}")
    print(f"Remaining stage budget: {remaining_budget}")
    print(f"Attempts in this invocation: {attempts_to_run}")

    if stage == "numba":
        print("Accepted Numba reference: experiments/accepted/numba_012.py")

    had_errors = False
    last_decision = "Completed"
    last_result = None

    for attempt in range(attempts_to_run):
        experiment_id = next_experiment_id(stage, existing)
        candidate_path = ROOT / "experiments" / f"{experiment_id}.py"

        print(f"\nProposal {attempt + 1}/{attempts_to_run}")
        print(f"Experiment ID: {experiment_id}")

        status.start(
            experiment_id,
            stage=stage,
            target=target,
            attempt=attempt + 1,
            total=attempts_to_run
        )

        proposal = None
        proposer_usage = None
        critic_result = None
        critic_usage = None
        result = None
        speedup = None

        try:
            # 1. Proposer generates a candidate.
            status.update("Proposer", "Running", "Generating optimization proposal")

            response = retry_ai_call(propose, stage, target)
            proposal = response["proposal"]
            proposer_usage = response.get("usage")

            candidate_path.parent.mkdir(parents=True, exist_ok=True)
            candidate_path.write_text(
                proposal["new_code"],
                encoding="utf-8"
            )

            status.update(
                "Proposer",
                "Completed",
                proposal.get("change_summary", "Candidate generated")
            )

            # 2. Critic reviews the candidate.
            status.update(
                "Critic",
                "Running",
                "Reviewing proposal against the current reference implementation"
            )

            critic_response = retry_ai_call(
                critique,
                proposal,
                critic_reference_code,
                profile_data,
                stage
            )

            critic_result = critic_response["critique"]
            critic_usage = critic_response.get("usage")
            recommendation = critic_result["recommendation"]

            print("Critic recommendation:", recommendation)

            status.update(
                "Critic",
                "Completed",
                f"{recommendation}; confidence "
                f"{critic_result.get('confidence', '—')}"
            )

            # 3. Only approved candidates reach the verifier.
            if recommendation != "APPROVE_FOR_VERIFICATION":
                decision = f"CRITIC_{recommendation}"

                status.update(
                    "Verifier",
                    "Skipped",
                    "Critic did not approve this proposal"
                )

            else:
                status.update(
                    "Verifier",
                    "Running",
                    "Checking scientific correctness and benchmarking runtime"
                )

                result = verify_candidate(candidate_path, stage)
                speedup = get_speedup(result, stage)

                if not result.get("passed", False):
                    decision = "REJECTED_CORRECTNESS"

                    status.update(
                        "Verifier",
                        "Failed",
                        result.get("reason", "Correctness verification failed")
                    )

                elif speedup < minimum_speedup:
                    decision = "NOT_ACCEPTED_BELOW_THRESHOLD"

                    status.update(
                        "Verifier",
                        "Completed",
                        f"Correctness passed, but speedup {speedup:.3f}x "
                        f"is below the {minimum_speedup:.3f}x threshold"
                    )

                else:
                    # This is deliberately not called ACCEPTED.
                    # Repeated independent benchmarking and promotion
                    # are separate steps not implemented by this loop.
                    decision = "PROVISIONAL_PASS_PENDING_REPEATED_BENCHMARK"

                    status.update(
                        "Verifier",
                        "Completed",
                        f"Correctness passed; provisional speedup {speedup:.3f}x"
                    )

            last_decision = decision
            last_result = result

            status.set_loop(
                "Running",
                detail=f"Experiment finished: {decision}",
                decision=decision,
                speedup=speedup
            )

            record = {
                "experiment_id": experiment_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "target": target,
                "hypothesis": proposal.get("hypothesis"),
                "change_summary": proposal.get("change_summary"),
                "predicted_speedup": proposal.get("predicted_speedup"),
                "proposer_usage": proposer_usage,
                "critic": critic_result,
                "critic_usage": critic_usage,
                "verification": result,
                "decision": decision,
                "speedup_vs_baseline": (
                    result.get("speedup_vs_baseline")
                    if isinstance(result, dict)
                    else None
                ),
                "measured_speedup": speedup,
                "candidate_file": str(candidate_path.relative_to(ROOT))
            }

            append_jsonl(LOG, record)
            existing.append(record)

            print("Decision:", decision)
            if speedup is not None:
                print(f"Measured speedup: {speedup:.3f}x")

        except KeyboardInterrupt:
            status.fail_running("Stopped by user")
            raise

        except Exception as exc:
            error_text = repr(exc)
            had_errors = True

            is_api_error = any(
                term in error_text.lower()
                for term in (
                    "503",
                    "unavailable",
                    "resource_exhausted",
                    "429",
                    "service unavailable",
                    "too many requests"
                )
            )

            decision = "API_ERROR" if is_api_error else "ERROR"
            last_decision = decision
            last_result = {"reason": error_text}

            status.fail_running(error_text)

            record = {
                "experiment_id": experiment_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "target": target,
                "decision": decision,
                "reason": error_text,
                "candidate_file": (
                    str(candidate_path.relative_to(ROOT))
                    if candidate_path.exists()
                    else None
                )
            }

            append_jsonl(LOG, record)
            existing.append(record)

            print(f"{decision}: {error_text}")

    final_state = (
        "Completed with errors"
        if had_errors
        else "Completed"
    )

    status.finish(
        final_state,
        {
            "last_decision": last_decision,
            "last_result": last_result,
            "attempts_run": attempts_to_run
        }
    )

    print("\nExperiment loop finished.")
    print("Log:", LOG)
    print("History:", HISTORY)
    print(f"Attempts run: {attempts_to_run}")


def retry_ai_call(function, *args, retries=3):
    for attempt in range(retries):
        try:
            return function(*args)

        except Exception as exc:
            error_text = repr(exc).lower()

            temporary_error = any(
                term in error_text
                for term in (
                    "503",
                    "unavailable",
                    "429",
                    "resource_exhausted",
                    "500",
                    "502"
                )
            )

            if not temporary_error or attempt == retries - 1:
                raise

            delay = 5 * (2 ** attempt)
            print(f"Temporary AI API error. Retrying in {delay}s...")
            time.sleep(delay)


if __name__ == "__main__":
    args = sys.argv[1:]

    selected_stage = args[0] if args else "numpy"
    selected_target = None
    max_attempts = None

    if len(args) > 1 and args[1] != "--once":
        selected_target = args[1]

    if "--once" in args:
        max_attempts = 1

    run(
        selected_stage,
        selected_target,
        max_attempts=max_attempts
    )
