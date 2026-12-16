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

General rules:
- Follow the requirements of the specified optimization stage.
- Preserve scientific assumptions unless the stage explicitly permits
  a specialized implementation with clearly stated restrictions.
- Do not modify validation or benchmark code.
- Do not repeat rejected ideas from experiment history.
- Explain the technical reason the change may improve performance.
- Do not claim a speedup without a technical reason.

For the numpy stage:
- Only modify functions belonging to the specified target.
- Examine the complete baseline and profiling results before proposing
  an optimization.
- Use measured profiling data to justify why the target is worth optimizing.
- Review all previous experiments, including their actual measured
  speedups and rejection reasons.
- Do not repeat an approach that has already failed, even if the
  implementation details differ only slightly.
- Consider alternative NumPy operations and data representations
  where they preserve the existing scientific behavior.
- Avoid assuming that fewer allocations or fewer lines of code
  automatically means better performance.
- Consider memory traffic, temporary arrays, broadcasting overhead,
  indexing costs, and computational complexity.
- Prefer one focused change with a measurable performance hypothesis.
- Preserve all function signatures.
- Preserve the RNG counter layout and random-number semantics.
- Preserve existing timer keys.
- Preserve bit-identical outputs.
- Return only replacement functions in new_code.

For the algorithmic stage:
- Create a standalone neutral-only simulation implementation.
- Do not replace or modify baseline.py.
- Define the function:
  simulate_neutral_counts(sizes, counts, rep, exp)
- Return H, A, history.
- H must have shape (G+1,).
- A must have shape (G+1,).
- history must have shape (G+1, L, k).
- Preserve the total number of gene copies at every locus.
- Use multinomial sampling to evolve allele counts.
- Each locus must evolve independently.
- Do not simulate individual genotypes.
- Do not implement selection, recombination, mutation, or
  individual-level management.
- Include all imports needed by the standalone implementation.
- Return a complete Python module in new_code.
- Do not copy an existing implementation supplied as a reference.
- The implementation must be compatible with statistical verification,
  not exact golden-output comparison.
"""

def propose(stage="numpy", target=None):

    baseline = (ROOT / "baseline.py").read_text(encoding="utf-8")
    profile = (ROOT / "outputs" / "profile.csv").read_text(
        encoding="utf-8"
    )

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

    config = json.loads(
        (ROOT / "config.json").read_text(encoding="utf-8")
    )

    stage_config = config["stages"][stage]

    if not stage_config["enabled"]:
        raise ValueError(f"Stage '{stage}' is disabled.")

    if stage == "numpy":
        stage_instructions = """
You are optimizing the statistics component of an existing
individual-based Wright-Fisher simulation using NumPy.

The specified target is the baseline function stats().

Study the complete stats() implementation, its callers,
profiling data, and previous experiment history.

Your task is to propose exactly ONE focused optimization
to stats().

You must:
- Modify only stats().
- Preserve its function signature.
- Preserve exact outputs, including H, A, and Q.
- Preserve all scientific behavior.
- Do not modify RNG behavior or unrelated functions.
- Review previous experiments and avoid repeating failed approaches.
- Explain the technical reason your proposed change may be faster.
- Consider memory allocations, temporary arrays, memory traffic,
  indexing costs, and computational complexity.
- Do not assume fewer lines of code means better performance.

Return only the replacement stats() function.
"""

    else:
        raise ValueError(f"Unsupported proposer stage: {stage}")

    prompt = f"""
CURRENT STAGE: {stage}
TARGET CONSTRAINT: {target if target else "Choose the most promising profiled component yourself."}

STAGE INSTRUCTIONS:
{stage_instructions}

ALLOWED TECHNIQUES:
{stage_config['allowed_techniques']}

VALIDATION GATE:
{stage_config['gate']}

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