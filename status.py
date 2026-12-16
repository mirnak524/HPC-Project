
"""Live optimization-loop status, written by loop.py and read by dashboard.qmd."""

import json
import os
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent / "outputs" / "status.json"
AGENTS = ("Proposer", "Critic", "Verifier")


def read():
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(data):
    """Atomic write. A status problem must never stop an experiment."""
    try:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")

        for _ in range(5):
            try:
                os.replace(tmp, PATH)
                return
            except PermissionError:
                time.sleep(0.05)

    except OSError as e:
        print("Status not written:", e)


def start(experiment_id, stage="", target="", attempt=1, total=1):
    now = time.time()
    idle = {"state": "Waiting", "detail": "", "since": now}

    _write({
        "experiment": experiment_id,
        "stage": stage,
        "target": target,
        "attempt": attempt,
        "total_attempts": total,
        "state": "Running",
        "loop_state": "Running",
        "message": "Starting experiment",
        "decision": "Pending",
        "speedup": None,
        "detail": "",
        "started_at": now,
        "updated_at": now,
        "agents": {name: dict(idle) for name in AGENTS},
        "last_result": None
    })


def update(agent, state, detail=""):
    data = read()
    now = time.time()
    agents = data.setdefault("agents", {})
    previous = agents.get(agent, {})

    agents[agent] = {
        "state": state,
        "detail": detail,
        "since": (
            previous.get("since", now)
            if previous.get("state") == state
            else now
        )
    }

    data["updated_at"] = now
    _write(data)


def set_loop(state, detail="", decision=None, speedup=None):
    data = read()
    data["state"] = state
    data["loop_state"] = state
    data["detail"] = detail
    data["updated_at"] = time.time()

    if decision is not None:
        data["decision"] = decision

    if speedup is not None:
        data["speedup"] = speedup

    _write(data)


def finish(decision, result=None):
    data = read()
    data["state"] = "Completed"
    data["loop_state"] = "Completed"
    data["decision"] = decision
    data["last_result"] = result
    data["message"] = f"Loop finished: {decision}"
    data["updated_at"] = time.time()
    _write(data)


def fail_running(reason):
    data = read()
    agents = data.get("agents", {})

    for name, info in agents.items():
        if info.get("state") == "Running":
            update(name, "Failed", reason)

    set_loop("Failed", detail=reason)
