"""
Optimization Proposer

Sends baseline code, profiling results, and experiment history to Gemini. 
Receives an optimized proposal containing a hypothesis, a summary of the 
proposed change, and replacement code for specific functions
"""


import json
from pathlib import Path
from pydantic import BaseModel, Field

from .llm import ask

ROOT = Path(__file__).resolve().parent.parent

class Proposal(BaseModel):
    hypothesis: str
    change_summary: str
    predicted_speedup: float = Field(gt=0)
    new_code: str

SYSTEM = """
You are an optimization proposer for a scientific Wright-Fisher
population genetics simulation written in Python and NumPy.

Your task is to propose exactly ONE code optimization.

Rules:
- Only modify functions belonging to the specified stage.
- Preserve all function signatures.
- Preserve the RNG counter layout and random-number semantics.
- Preserve existing timer keys.
- Do not modify scientific model assumptions.
- Do not modify validation or benchmark code.
- In exact mode, preserve bit-identical outputs.
- Do not repeat rejected ideas from experiment history.
- Return only replacement functions in new_code.
- Explain the technical reason the change may improve performance.
- Do not claim a speedup without a technical reason.
"""

def propose(stage="numpy", target="genotype gather + copy"):
    baseline = (ROOT / "baseline.py").read_text(encoding="utf-8")
    profile = (ROOT / "outputs" / "profile.csv").read_text(encoding="utf-8")

    history_files = [
        ROOT / "experiments" / "history.jsonl",
        ROOT / "experiments" / "log.jsonl"
    ]

    history = "\n".join(
        f"EXPERIMENT HISTORY FROM {path.name}:\n"
        + path.read_text(encoding="utf-8")
        for path in history_files
        if path.exists()
    )

    if not history:
        history = "No previous experiments."

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    stage_config = config["stages"][stage]

    if not stage_config["enabled"]:
        raise ValueError(f"Stage '{stage}' is disabled.")

    prompt = f"""
CURRENT STAGE: {stage}
TARGET FUNCTION / HOTSPOT: {target}

Focus exclusively on optimizing the genotype gathering and copying
operation inside simulate(). Do not modify choose_parents, gamete_bits,
stats, or any validation functions.

ALLOWED TECHNIQUES: {stage_config['allowed_techniques']}
VALIDATION GATE: {stage_config['gate']}

BASELINE SOURCE:
{baseline}

PROFILE:
{profile}

EXPERIMENT HISTORY:
{history}

Return exactly one optimization proposal.
"""

    proposal, usage = ask(SYSTEM, prompt, Proposal)

    return {
        "proposal": proposal.model_dump(),
        "usage": usage
    }
