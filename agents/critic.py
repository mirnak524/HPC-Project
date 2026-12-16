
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

Your job is to evaluate proposals against the requirements of their
specific optimization stage.

General requirements:
1. Evaluate technical plausibility.
2. Identify scientific and implementation risks.
3. Evaluate whether the expected performance improvement is credible.
4. Consider additional allocations and memory traffic.
5. Be skeptical of unsupported speedup claims.
6. The verifier, not you, determines actual correctness and speedup.

Recommendation must be one of:
APPROVE_FOR_VERIFICATION
REVISE
REJECT

Do not reject a proposal merely because it changes an implementation
detail that the current stage explicitly permits.
"""


NUMPY_RULES = """
STAGE: NUMPY VECTORIZATION

This stage optimizes the existing individual-based simulation.

Requirements:
- Preserve function signatures and return values.
- Preserve Philox counter layout and random-number semantics.
- Preserve genotype shape, dtype, and biological interpretation.
- Preserve timer keys and measurement boundaries.
- Preserve scientific assumptions and supported functionality.
- Do not modify validation or benchmark logic.

Reject proposals that violate these requirements.
"""


ALGORITHMIC_RULES = """
STAGE: ALGORITHMIC NEUTRAL-ONLY OPTIMIZATION

The goal is to introduce a specialized neutral-only simulation
using direct allele-count sampling instead of individual genotypes.

The following changes are INTENTIONAL and are not reasons by
themselves to reject a proposal:
- Replacing individual-level simulation with allele-count sampling.
- Using a different function signature or return structure.
- Not producing individual genotype arrays.
- Not supporting selection, deleterious loci, or individual-level
  management in this specialized implementation.
- Using a different random-number generator from the baseline.

Scientific requirements:
- For each locus, sample the next generation's allele counts from
  a multinomial distribution.
- Use 2*N_next gene copies and probabilities derived from the
  previous generation's allele counts divided by 2*N_previous.
- Maintain nonnegative integer allele counts.
- Maintain exactly 2*N gene copies per locus in every generation.
- Preserve the neutral Wright-Fisher marginal transition behavior.
- Produce correctly calculated heterozygosity and allele richness.
- Do not claim support for selection or individual-level behavior.

Important limitations:
- Independent sampling across loci may change cross-locus
  correlations and replicate-level variance.
- A different RNG means exact Philox reproducibility is not expected.
- These differences must be documented, not automatically treated
  as correctness failures.
- The original individual-based baseline must remain unchanged.
- This specialized algorithm must not replace the general-purpose
  simulation.

Evaluate whether the proposed implementation is scientifically
consistent with these requirements.

The statistical verifier will independently test mean behavior,
theoretical expectations, allele-count consistency, variance
differences, and performance.

Reject proposals that violate the neutral transition mathematics
or make unsupported scientific claims.
"""


NUMBA_RULES = """
STAGE: NUMBA COMPILED CPU OPTIMIZATION

The goal is to optimize the existing individual-based simulation
using Numba compilation and, where appropriate, multicore CPU
execution.

Requirements:
- Preserve the original scientific model and supported functionality.
- Preserve function signatures and return values unless a change
  is explicitly justified and compatible with the existing workflow.
- Preserve Philox counter layout and random-number semantics.
- Preserve genotype shape, dtype, and biological interpretation.
- Preserve timer keys and measurement boundaries.
- Preserve exact simulation outputs and golden-reference behavior.
- Do not modify validation, benchmark, or protected functions.
- Use Numba features in technically valid ways.
- Ensure parallel execution, if proposed, is race-free.
- Do not introduce changes from the neutral-only algorithmic path.
- Consider compilation overhead separately from steady-state runtime.
- Evaluate whether the proposed optimization addresses a measured
  performance bottleneck.

Pay particular attention to:
- Whether the proposed operations are supported by Numba.
- Whether compiled functions have compatible input and output types.
- Whether parallel iterations are independent.
- Whether random-number behavior remains unchanged.
- Whether compilation or thread-launch overhead could outweigh
  the expected performance benefit.

Reject proposals that compromise scientific correctness,
reproducibility, or safe parallel execution.

EXACT FLOATING-POINT PRESERVATION:
- Preserve the original NumPy floating-point calculation sequence exactly.
- Do not replace NumPy reductions with sequential Numba accumulations.
- Do not change division into multiplication by a reciprocal.
- Do not change the order of arithmetic operations.
- Do not use fastmath.
- Integer counting operations may be compiled, but the calculation of H and Q
  must preserve the original baseline's NumPy operations and reduction order.
- A candidate must pass the exact golden-reference gate before benchmarking.
"""


def critique(proposal, baseline, profile, stage="numpy"):
    if stage == "algorithmic":
        stage_rules = ALGORITHMIC_RULES
    elif stage == "numpy":
        stage_rules = NUMPY_RULES
    elif stage == "numba":
        stage_rules = NUMBA_RULES
    else:
        raise ValueError(f"Unsupported critic stage: {stage}")

    prompt = f"""
{stage_rules}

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

Evaluate this proposal independently against the requirements
of the specified stage.
"""

    result, usage = ask(SYSTEM, prompt, Critique)

    return {
        "critique": result.model_dump(),
        "usage": usage
    }
