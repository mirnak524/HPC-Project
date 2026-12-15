"""Live agent status, written by loop.py and read by dashboard.qmd."""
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
        PATH.parent.mkdir(exist_ok=True)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp, PATH)
                return
            except PermissionError:  # Windows: reader has the file open
                time.sleep(0.05)
    except OSError as e:
        print("Status not written:", e)


def start(experiment_id):
    idle = {"state": "Waiting", "detail": "", "since": time.time()}
    _write({"experiment": experiment_id,
            "agents": {a: dict(idle) for a in AGENTS}})


def update(agent, state, detail=""):
    data = read()
    data.setdefault("agents", {})[agent] = {
        "state": state, "detail": detail, "since": time.time()}
    _write(data)


def fail_running(reason):
    for agent, info in read().get("agents", {}).items():
        if info["state"] == "Running":
            update(agent, "Failed", reason)