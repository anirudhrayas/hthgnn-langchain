"""
Critique / self-check node — second LLM pass over the full report.

Checks for:
- Contradictory risk tiers (e.g. critical mortality + low LOS)
- Drug names not matching MIMIC vocabulary
- Hallucinated ICD codes in explanations
- Drug recommendations that conflict with flagged interactions
- Implausible clinical reasoning
"""

from __future__ import annotations
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """You are a senior clinical informatics physician reviewing an AI-generated clinical risk assessment report.

Your role is quality assurance. Check the report for:
1. **Contradiction check**: Are the four risk predictions internally consistent?
   - A patient with critical mortality risk should typically have high LOS and elevated readmission risk
   - Flag if any two predictions are implausibly inconsistent
2. **Drug safety check**: Do the recommended drugs conflict with any interaction warnings?
   If an interaction was flagged but the drug still appears in the final recommendation, flag it.
3. **Clinical plausibility**: Does the written clinical reasoning match the diagnosis codes and medications listed?
   Flag any ICD codes or drug names cited in the narrative that are not in the clinical profile.
4. **Confidence assessment**: Overall, how confident are you in the clinical accuracy of this report?

Be concise and specific. Only flag genuine concerns, not stylistic issues.
If the report looks clinically sound, say so."""

USER_TEMPLATE = """## Full Clinical Report
{final_report}

## Supporting Data for Cross-Check
**Diagnoses in profile:** {diagnoses}
**Medications in profile:** {medications}
**Mortality probability:** {mort_prob}
**Readmission probability:** {readm_prob}
**LOS bucket:** {los_bucket} ({los_label})
**Flagged drug interactions:** {interactions}

Please perform a critical review and flag any concerns."""


class CritiqueOutput(BaseModel):
    issues: list[str] = Field(
        description="List of specific issues found. Empty list if no concerns.",
        default_factory=list,
    )
    severity: Literal["none", "minor", "major"] = Field(
        description="Overall severity of issues found"
    )
    overall_confidence: Literal["high", "medium", "low"] = Field(
        description="Overall confidence in the clinical accuracy of the report"
    )
    summary: str = Field(
        description="1–2 sentence QA summary"
    )


def run_critique(
    final_report: str,
    context_dict: dict,
    mortality_output: object | None,
    readmission_output: object | None,
    drug_rec_output: object | None,
    model: str = "claude-sonnet-4-6",
) -> CritiqueOutput:
    diagnoses   = context_dict.get("diagnosis_codes", [])[:10]
    medications = context_dict.get("medications", [])[:10]
    mort_prob   = context_dict.get("mort_prob", 0.0)
    readm_prob  = context_dict.get("readm_prob", 0.0)
    los_bucket  = context_dict.get("los_bucket", 0)
    los_label   = context_dict.get("los_label", "—")

    removed_interactions = getattr(drug_rec_output, "removed_for_interaction", [])
    recommended_drugs    = [
        d.name for d in getattr(drug_rec_output, "recommended", [])
    ]
    # Drugs that were flagged but still appear in recommendations
    leaked_interactions = [d for d in removed_interactions if d in recommended_drugs]
    interaction_str = (
        f"{len(removed_interactions)} drug(s) removed for interactions: "
        f"{', '.join(removed_interactions)}"
        if removed_interactions
        else "None"
    )

    llm       = ChatAnthropic(model=model, temperature=0.0)
    structured = llm.with_structured_output(CritiqueOutput)
    prompt     = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE),
    ])
    chain = prompt | structured

    try:
        result = chain.invoke({
            "final_report": final_report,
            "diagnoses":    ", ".join(diagnoses) or "None listed",
            "medications":  ", ".join(medications) or "None listed",
            "mort_prob":    f"{mort_prob:.1%}",
            "readm_prob":   f"{readm_prob:.1%}",
            "los_bucket":   los_bucket,
            "los_label":    los_label,
            "interactions": interaction_str,
        })
    except Exception as e:
        result = CritiqueOutput(
            issues=[f"Critique failed: {e}"],
            severity="minor",
            overall_confidence="low",
            summary="Critique step encountered an error.",
        )

    # Automatically flag leaked interaction drugs
    for d in leaked_interactions:
        result.issues.insert(0, f"SAFETY: {d} was flagged for interaction but appears in final recommendations.")
    if leaked_interactions:
        result.severity = "major"
        result.overall_confidence = "low"

    return result
