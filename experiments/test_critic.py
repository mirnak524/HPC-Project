from pathlib import Path

from agents.critic import critique

ROOT = Path(__file__).resolve().parent.parent

baseline = (ROOT / "baseline.py").read_text(encoding="utf-8")
profile = (ROOT / "outputs" / "profile.csv").read_text(encoding="utf-8")
candidate = (
    ROOT / "experiments" / "genotype_gather_001.py"
).read_text(encoding="utf-8")

proposal = {
    "hypothesis": (
        "Preallocating the target genotype array and assigning "
        "parental genotypes directly avoids np.stack overhead."
    ),
    "change_summary": (
        "Replaced np.stack with np.empty and two slice assignments."
    ),
    "predicted_speedup": 1.05,
    "new_code": candidate
}

result = critique(proposal, baseline, profile)

print("CRITIQUE:")
for key, value in result["critique"].items():
    print(f"{key}: {value}")

print("USAGE:", result["usage"])
