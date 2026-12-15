
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from agents.proposer import propose

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

LOG = ROOT / "experiments" / "log.jsonl"
HISTORY = ROOT / "experiments" / "history.jsonl"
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

    print(f"Stage: {stage}")
    print(f"Target: {target}")
    print(f"Remaining proposal budget: {remaining}")

    for attempt in range(remaining):
        history = read_jsonl(HISTORY) + read_jsonl(LOG)

        print(f"\nProposal {attempt + 1}/{remaining}")

        try:
            response = propose(stage, target)
            proposal = response["proposal"]
            usage = response["usage"]

            candidate_name = f"{stage}_{stage_count + attempt + 1:03d}.py"
            candidate_path = ROOT / "experiments" / candidate_name

            candidate_path.write_text(
                proposal["new_code"],
                encoding="utf-8"
            )

            result = verify_candidate(candidate_path)

            speedup = result.get("speedup_vs_baseline", 0)

            if not result.get("passed", False):
                decision = "REJECTED_CORRECTNESS"
            elif speedup < minimum_speedup:
                decision = "NOT_ACCEPTED_BELOW_THRESHOLD"
            else:
                decision = "PROVISIONAL_PASS_PENDING_REPEATED_BENCHMARK"

            record = {
                "experiment_id": candidate_path.stem,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "target": target,
                "hypothesis": proposal["hypothesis"],
                "change_summary": proposal["change_summary"],
                "predicted_speedup": proposal["predicted_speedup"],
                "usage": usage,
                "verification": result,
                "decision": decision,
                "candidate_file": str(candidate_path.relative_to(ROOT))
            }

        except Exception as e:
            record = {
                "experiment_id": f"{stage}_{stage_count + attempt + 1:03d}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "target": target,
                "decision": "ERROR",
                "reason": repr(e)
            }

        append_jsonl(LOG, record)

        print("Decision:", record["decision"])

        if "verification" in record:
            print("Speedup:", record["verification"].get(
                "speedup_vs_baseline", "unavailable"
            ))

    print("\nExperiment loop finished.")
    print("Log:", LOG)


if __name__ == "__main__":
    run()
