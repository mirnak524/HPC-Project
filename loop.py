
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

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


def verify_candidate(candidate_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "agents" / "verifier.py"),
            str(candidate_path)
        ],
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
        "stdout": result.stdout[-2000:],
        "stderr": result.stderr[-2000:]
    }


def run(stage="numpy", target="genotype gather + copy"):
    stage_config = CONFIG["stages"][stage]

    if not stage_config["enabled"]:
        raise ValueError(f"Stage {stage!r} is disabled.")

    budget = CONFIG["optimization"]["max_proposals_per_stage"]
    minimum_speedup = CONFIG["optimization"]["minimum_speedup"]

    existing = read_jsonl(LOG)
    stage_count = sum(r.get("stage") == stage for r in existing)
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

        experiment_id = f"{stage}_{stage_count + attempt + 1:03d}"

        try:
            # 1. Generate proposal
            response = propose(stage, target)
            proposal = response["proposal"]
            proposer_usage = response["usage"]

            candidate_path = ROOT / "experiments" / f"{experiment_id}.py"
            candidate_path.write_text(
                proposal["new_code"],
                encoding="utf-8"
            )

            # 2. Ask critic to evaluate proposal
            proposal_object = SimpleNamespace(**proposal)

            critic_response = critique(
                proposal_object,
                baseline_code,
                profile_data
            )

            critic_result = critic_response["critique"]
            critic_usage = critic_response["usage"]

            recommendation = critic_result["recommendation"]

            print("Critic recommendation:", recommendation)

            # 3. Only approved proposals reach the verifier
            if recommendation != "APPROVE_FOR_VERIFICATION":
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
                    "verification": None,
                    "decision": f"CRITIC_{recommendation}",
                    "candidate_file": str(candidate_path.relative_to(ROOT))
                }

            else:
                # 4. Verify correctness and measure initial speedup
                result = verify_candidate(candidate_path)
                speedup = result.get("speedup_vs_baseline", 0)

                if not result.get("passed", False):
                    decision = "REJECTED_CORRECTNESS"
                elif speedup < minimum_speedup:
                    decision = "NOT_ACCEPTED_BELOW_THRESHOLD"
                else:
                    decision = "PROVISIONAL_PASS_PENDING_REPEATED_BENCHMARK"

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

        except Exception as e:
            record = {
                "experiment_id": experiment_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "target": target,
                "decision": "ERROR",
                "reason": repr(e)
            }

        append_jsonl(LOG, record)

        print("Decision:", record["decision"])

        if record.get("verification") is not None:
            print(
                "Speedup:",
                record["verification"].get(
                    "speedup_vs_baseline", "unavailable"
                )
            )

    print("\nExperiment loop finished.")
    print("Log:", LOG)


if __name__ == "__main__":
    run()
