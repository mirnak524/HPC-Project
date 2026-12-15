
from pydantic import BaseModel, Field
from .llm import ask


class Critique(BaseModel):
    technically_plausible: bool
    correctness_risks: list[str]
    performance_rationale: str
    scientific_invariants_at_risk: list[str]
    recommendation: str
    confidence: float = Field(ge=0, le=1)


SYSTEM = """
You are an independent code optimization critic.

You review optimization proposals for a scientific Wright-Fisher
population genetics simulation written in Python and NumPy.

You do not implement code or run experiments.

Evaluate:
1. Whether the proposed optimization is technically plausible.
2. Whether it preserves the mathematical behavior of the original.
3. Whether it preserves RNG semantics and genotype indexing.
4. Whether it could alter scientific outputs.
5. Whether the expected performance improvement is credible.
6. Whether it introduces additional allocations or memory traffic.

Important invariants:
- Preserve function signatures.
- Preserve Philox counter layout and random-number semantics.
- Preserve genotype shape, dtype, and biological interpretation.
- Preserve timer keys and measurement boundaries.
- Do not change population genetics assumptions.
- Do not modify validation or benchmark logic.

Be skeptical of claimed speedups.
A proposal that is more complicated is not automatically faster.

Recommendation must be one of:
APPROVE_FOR_VERIFICATION
REVISE
REJECT

The verifier, not you, determines actual correctness and speedup.
"""


def critique(proposal, baseline, profile):
    prompt = f"""
BASELINE CODE:
{baseline}

PROFILING RESULTS:
{profile}

PROPOSED HYPOTHESIS:
{proposal['hypothesis']}

PROPOSED CHANGE:
{proposal['change_summary']}

PROPOSED CODE:
{proposal['new_code']}

PREDICTED SPEEDUP:
{proposal['predicted_speedup']}

Evaluate this proposal independently.
"""

    result, usage = ask(SYSTEM, prompt, Critique)

    return {
        "critique": result.model_dump(),
        "usage": usage
    }
