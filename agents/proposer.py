"""
Optimization Proposer

Sends baseline code, accepted implementations, profiling results,
and experiment history to Gemini.

Receives one optimization proposal with a hypothesis, summary,
and candidate code.
"""

import json
from pathlib import Path
from pydantic import BaseModel, Field

from .llm import ask

ROOT = Path(__file__).resolve().parent.parent

PROTECTED = (
    "check_philox", "check_exact", "check_selection",
    "validate", "gate", "gate_H", "mean_se",
    "time_config", "make_counts", "run_reps",
    "bottleneck_sizes", "GOLDEN", "STAGES"
)


class Proposal(BaseModel):
    hypothesis: str
    change_summary: str
    predicted_speedup: float = Field(gt=0)
    new_code: str


SYSTEM = """
You are an optimization proposer for a scientific Wright-Fisher
population genetics simulation written in Python and NumPy.

Propose exactly ONE focused optimization per request.

GENERAL RULES:
- Follow the specified optimization stage.
- Preserve scientific assumptions and model behavior.
- Do not modify validation, benchmarking, or protected functions.
- Do not repeat failed approaches from experiment history.
- Use measured profiling results to justify the target.
- Explain why the proposed change may improve performance.
- Do not invent measured speedups.
- Prefer focused changes with a measurable hypothesis.

NUMPY RULES:
- Modify only the specified target function.
- Preserve its signature and exact outputs.
- Preserve RNG behavior and timer keys.
- Return only the replacement function.

ALGORITHMIC RULES:
- Create a standalone neutral-only simulation.
- Define simulate_neutral_counts(sizes, counts, rep, exp).
- Return H, A, history.
- H and A must have shape (G+1,).
- history must have shape (G+1, L, k).
- Preserve gene-copy totals.
- Use multinomial sampling.
- Evolve each locus independently.
- Do not simulate individual genotypes.
- Do not implement selection, recombination, mutation, or
  individual-level management.
- Return a complete standalone Python module.

NUMBA RULES:
- The supplied accepted Numba implementation is the starting point.
- Preserve all accepted optimizations.
- Propose exactly ONE additional optimization.
- Do not modify protected functions or constants.
- Do not redefine protected names, even if copying their original
  implementation would appear harmless.
- Do not copy the complete baseline module.
- Do not replace the accepted implementation with baseline code.
- Preserve function signatures, RNG semantics, and timer keys.
- Preserve exact scientific outputs.
- Preserve original NumPy floating-point operation order.
- Do not use fastmath.
- Use @njit(cache=False) for every Numba function.
- Parallel loops must be race-free.
- Do not introduce a neutral-only algorithmic path.
- Include all required imports.
- Return a cumulative overlay containing:
    1. The accepted Numba helper functions that are still needed.
    2. The accepted replacement stats() function.
    3. Any new helper functions.
    4. Any functions being replaced by this proposal.
- Include only imports and functions/constants needed for the overlay.
- Do not include any protected definitions.
- Do not include unchanged baseline functions.
- If replacing simulate(), include its complete replacement body.
- The candidate must retain the accepted Numba statistics optimization
  even when the new change targets another part of the simulation.
- Explain the expected performance benefit and any relevant overhead.
"""


def propose(stage="numpy", target=None):

    baseline = (ROOT / "baseline.py").read_text(encoding="utf-8")

    profile = (ROOT / "outputs" / "profile.csv").read_text(
        encoding="utf-8"
    )

    accepted_code = ""

    if stage == "numba":
        accepted_path = (
            ROOT / "experiments" / "accepted" / "numba_012.py"
        )

        if not accepted_path.exists():
            raise FileNotFoundError(
                f"Accepted Numba implementation not found: {accepted_path}"
            )

        accepted_code = accepted_path.read_text(encoding="utf-8")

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
You are optimizing the stats() function of the individual-based
Wright-Fisher simulation using NumPy.

Propose exactly ONE focused change to stats().

Requirements:
- Study the complete baseline stats() implementation.
- Use the profiling results and experiment history.
- Modify only stats().
- Preserve its function signature.
- Preserve exact H, A, and Q outputs.
- Preserve all scientific behavior.
- Do not modify RNG behavior or unrelated functions.
- Avoid previously failed approaches.
- Consider memory traffic, allocations, indexing, and complexity.
- Return only the replacement stats() function.
"""

    elif stage == "numba":

        stage_instructions = f"""
You are continuing the accepted Numba optimization sequence.

CURRENT ACCEPTED IMPLEMENTATION:
The following implementation is the authoritative starting point.
It has passed repeated exact verification and must be preserved.

{accepted_code}

YOUR TASK:
Propose exactly ONE additional optimization on top of this
accepted implementation.

CUMULATIVE REQUIREMENTS:
- Retain the accepted _compute_allele_counts helper.
- Retain the accepted stats() replacement.
- Retain any other accepted Numba changes.
- Add your new optimization without undoing accepted changes.
- If your new optimization replaces an existing function, provide
  that function's complete replacement implementation.
- Include every helper required by the cumulative implementation.
- Return a minimal cumulative overlay, not a complete simulation file.

PROTECTED NAMES:
{", ".join(PROTECTED)}

Never define, assign, or replace any of these names in new_code.

IMPORTANT OUTPUT FORMAT:
new_code must contain only:
- Required imports.
- Accepted Numba helper functions needed by the candidate.
- Accepted replacement stats() function.
- New helper functions.
- Complete replacement functions for the new optimization.

Do NOT include:
- check_philox()
- check_exact()
- check_selection()
- validate()
- gate()
- gate_H()
- mean_se()
- time_config()
- make_counts()
- run_reps()
- bottleneck_sizes()
- GOLDEN
- STAGES
- Any other unchanged baseline functions.

Do not copy baseline.py or the complete accepted file.

REVIEW BEFORE RESPONDING:
1. Confirm stats() still uses the accepted Numba implementation.
2. Confirm all required helper functions are included.
3. Confirm no protected names are defined or assigned.
4. Confirm the candidate is cumulative.
5. Confirm only one new optimization is proposed.
6. Confirm exact scientific behavior is preserved.

Return the cumulative overlay in new_code.
"""

    elif stage == "algorithmic":

        stage_instructions = """
Create a standalone neutral-only simulation implementation.

Define:
simulate_neutral_counts(sizes, counts, rep, exp)

Return H, A, history.

Requirements:
- H shape: (G+1,)
- A shape: (G+1,)
- history shape: (G+1, L, k)
- Preserve gene-copy totals.
- Use multinomial sampling to evolve allele counts.
- Evolve each locus independently.
- Do not simulate individual genotypes.
- Do not implement selection, recombination, mutation, or
  individual-level management.
- Include all imports.
- Return a complete standalone Python module.
- The implementation must be compatible with statistical
  verification, not exact golden-output comparison.
"""

    else:
        raise ValueError(f"Unsupported proposer stage: {stage}")

    prompt = f"""
CURRENT STAGE: {stage}

TARGET:
{target if target else "Choose the most promising profiled component."}

STAGE INSTRUCTIONS:
{stage_instructions}

ALLOWED TECHNIQUES:
{stage_config['allowed_techniques']}

VALIDATION GATE:
{stage_config['gate']}

IMMUTABLE BASELINE SOURCE:
{baseline}

PROFILE:
{profile}

EXPERIMENT HISTORY:
{history}

Return exactly one optimization proposal.
Follow the required new_code format precisely.
"""

    proposal, usage = ask(SYSTEM, prompt, Proposal)

    return {
        "proposal": proposal.model_dump(),
        "usage": usage
    }