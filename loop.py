import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import status
import time

from agents.proposer import propose
from agents.critic import critique

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

LOG = ROOT / "experiments" / "log.jsonl"
HISTORY = ROOT / "experiments" / "history.jsonl"
BASELINE = ROOT / "baseline.py"
PROFILE = ROOT / "outputs" / "profile.csv"

VERIFY_TIMEOUT = CONFIG["verification"]["timeout_seconds"] + 15


def read_jsonl(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def verify_candidate(candidate_path, stage="numpy"):
    if stage == "algorithmic":
        command = [
            sys.executable,
            str(ROOT / "agents" / "verifier.py"),
            "--stat-worker",
            str(candidate_path)
        ]
    else:
        command = [
            sys.executable,
            str(ROOT / "agents" / "verifier.py"),
            str(candidate_path)
        ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=VERIFY_TIMEOUT
    )

    for line in result.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])

    return {
        "passed": False,
        "reason": "Verifier did not return a RESULT line",
        "returncode": result.returncode,
        "stdout": result.stdout[-2000:],
        "stderr": result.stderr[-2000:]
    }


def run(stage="numpy", target=None):
    stage_config = CONFIG["stages"][stage]

    if target is None:
        if stage == "algorithmic":
            target = "neutral allele-count simulation"
        elif stage == "numpy":
            target = "statistics (stats function)"

    if stage not in ("numpy", "algorithmic"):
        raise ValueError(f"Unsupported stage: {stage}")

    if not stage_config["enabled"]:
        raise ValueError(f"Stage {stage!r} is disabled.")

    budget = CONFIG["optimization"]["max_proposals_per_stage"]
    minimum_speedup = CONFIG["optimization"]["minimum_speedup"]

    existing = read_jsonl(LOG)

    # API and infrastructure errors do not consume proposal budget.
    stage_count = sum(
        r.get("stage") == stage
        and r.get("decision") not in ("ERROR", "API_ERROR")
        for r in existing
    )

    remaining = budget - stage_count

    if remaining <= 0:
        print(f"Proposal budget exhausted for stage: {stage}")
        return

    baseline_code = BASELINE.read_text(encoding="utf-8")
    profile_data = PROFILE.read_text(encoding="utf-8")

    print(f"Stage: {stage}")
    print(f"Target: {target}")
    print(f"Remaining proposal budget: {remaining}")

    for attempt in range(remaining):
        print(f"\nProposal {attempt + 1}/{remaining}")

        all_ids = [
            r.get("experiment_id", "")
            for r in existing
            if r.get("stage") == stage
        ]

        next_id = max(
            [int(x.split("_")[-1]) for x in all_ids if x.split("_")[-1].isdigit()]
            or [0]
        ) + 1

        experiment_id = f"{stage}_{next_id + attempt:03d}"

        try:
            # 1. Generate proposal
            status.start(experiment_id)
            status.update("Proposer", "Running")
            response = retry_ai_call(propose, stage, target)
            proposal = response["proposal"]
            proposer_usage = response["usage"]

            candidate_path = ROOT / "experiments" / f"{experiment_id}.py"
            candidate_path.write_text(
                proposal["new_code"],
                encoding="utf-8"
            )

            status.update("Proposer", "Completed", proposal["change_summary"])

            # 2. Ask critic to evaluate proposal
            critic_response = retry_ai_call(
                critique, proposal, baseline_code, profile_data, stage
            )

            critic_result = critic_response["critique"]
            critic_usage = critic_response["usage"]

            recommendation = critic_result["recommendation"]

            print("Critic recommendation:", recommendation)
            status.update("Critic", "Completed",
                          f"{recommendation}, confidence {critic_result['confidence']:.2f}")

            # 3. Only approved proposals reach the verifier
            if recommendation != "APPROVE_FOR_VERIFICATION":
                result = None
                status.update("Verifier", "Skipped", "Critic did not approve")
                decision = f"CRITIC_{recommendation}"
            else:
                # 4. Verify correctness and measure speedup
                status.update("Verifier", "Running", "Correctness and benchmark checks")
                result = verify_candidate(candidate_path, stage)
                speedup = result.get("speedup_vs_baseline", 0)

                if not result.get("passed", False):
                    decision = "REJECTED_CORRECTNESS"
                elif speedup < minimum_speedup:
                    decision = "NOT_ACCEPTED_BELOW_THRESHOLD"
                else:
                    decision = "PROVISIONAL_PASS_PENDING_REPEATED_BENCHMARK"

                if result.get("passed", False):
                    status.update("Verifier", "Completed", f"{decision}, {speedup:.3f}x")
                else:
                    status.update("Verifier", "Failed", result.get("reason", ""))

            record = {
                "experiment_id": experiment_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "target": target,
                "hypothesis": proposal["hypothesis"],
                "change_summary": proposal["change_summary"],
                "predicted_speedup": proposal["predicted_speedup"],
                "proposer_usage": proposer_usage,
                "critic": critic_result,
                "critic_usage": critic_usage,
                "verification": result,
                "decision": decision,
                "candidate_file": str(candidate_path.relative_to(ROOT))
            }

            append_jsonl(LOG, record)

        except KeyboardInterrupt:
            status.fail_running("Stopped by user")
            raise

        except Exception as e:
            error_text = repr(e)

            is_api_error = any(
                term in error_text.lower()
                for term in (
                    "503", "unavailable", "resource_exhausted",
                    "429", "service unavailable", "too many requests"
                )
            )

            status.fail_running(error_text)

            record = {
                "experiment_id": experiment_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "target": target,
                "decision": "API_ERROR" if is_api_error else "ERROR",
                "reason": error_text,
            }

            append_jsonl(LOG, record)

    print("\nExperiment loop finished.")
    print("Log:", LOG)


def retry_ai_call(function, *args, retries=3):
    for attempt in range(retries):
        try:
            return function(*args)
        except Exception as e:
            error_text = repr(e).lower()

            temporary_error = any(
                term in error_text
                for term in ("503", "unavailable", "429",
                             "resource_exhausted", "500", "502")
            )

            if not temporary_error or attempt == retries - 1:
                raise

            delay = 5 * (2 ** attempt)
            print(f"Temporary AI API error. Retrying in {delay}s...")
            time.sleep(delay)


if __name__ == "__main__":
    selected_stage = sys.argv[1] if len(sys.argv) > 1 else "numpy"
    selected_target = sys.argv[2] if len(sys.argv) > 2 else None
    run(selected_stage, selected_target)