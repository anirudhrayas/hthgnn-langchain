"""
Mortality reasoning agent.

Receives:  Heterogeneous Temporal Hyper-GNN mortality probability + clinical context block
Produces:  MortalityOutput — structured clinical rationale + risk tier
"""

from __future__ import annotations
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """You are a critical care physician reviewing an ICU risk assessment for a hospitalised patient.

You will be given:
1. A structured EHR snapshot (diagnoses, medications, procedures, prior visits)
2. A model-predicted in-hospital mortality probability from a validated clinical AI system

Your task:
- Identify the top 3 clinical factors most likely driving this mortality risk
- Cite specific diagnoses, medications, or lab patterns from the patient profile
- Flag any red flags: findings where the risk estimate seems inconsistent with the profile
- Write a concise (2–3 sentence) clinical narrative explaining the risk

Be precise and clinical. Do not hallucinate diagnoses not present in the profile.
If the model probability seems implausible given the clinical picture, note this explicitly."""

USER_TEMPLATE = """## Patient Clinical Profile
{context_block}

## Model Prediction
Predicted in-hospital mortality probability: **{mort_prob:.1%}** (model-assigned tier: {mort_tier})

## Similar Historical Patients
{cohort_summary}

Please analyse this case and provide a structured mortality risk assessment."""


class MortalityOutput(BaseModel):
    risk_probability: float = Field(
        description="Pass-through of HT-HGNN mortality probability [0.0–1.0]"
    )
    risk_tier: Literal["low", "moderate", "high", "critical"] = Field(
        description="Clinical risk tier derived from probability"
    )
    primary_factors: list[str] = Field(
        description="Top 1–3 clinical factors driving mortality risk, each ≤15 words",
        max_length=3,
    )
    red_flags: list[str] = Field(
        description="Findings the LLM flags as surprising or contradictory (may be empty)",
        default_factory=list,
    )
    explanation: str = Field(
        description="2–3 sentence clinical narrative explaining the mortality risk"
    )


def _tier(prob: float) -> str:
    if prob < 0.10:
        return "low"
    if prob < 0.30:
        return "moderate"
    if prob < 0.60:
        return "high"
    return "critical"


def build_mortality_chain(model: str = "claude-sonnet-4-6", temperature: float = 0.1):
    llm = ChatAnthropic(model=model, temperature=temperature)
    structured = llm.with_structured_output(MortalityOutput)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE),
    ])
    return prompt | structured


def run_mortality_agent(
    context_block: str,
    gnn_scores: dict,
    similar_patients: list[dict],
    model: str = "claude-sonnet-4-6",
) -> MortalityOutput:
    mort_prob = gnn_scores.get("mort_prob", 0.0)
    cohort_summary = _build_cohort_summary(similar_patients)

    chain = build_mortality_chain(model=model)
    result = chain.invoke({
        "context_block": context_block,
        "mort_prob":     mort_prob,
        "mort_tier":     _tier(mort_prob),
        "cohort_summary": cohort_summary,
    })
    # Ensure pass-through probability is preserved
    result.risk_probability = mort_prob
    result.risk_tier = _tier(mort_prob)
    return result


def _build_cohort_summary(similar_patients: list[dict]) -> str:
    if not similar_patients:
        return "No similar patients available for comparison."
    n = len(similar_patients)
    n_mort = sum(1 for p in similar_patients if p.get("mort_label") == 1)
    return (
        f"{n} similar patients: {n_mort}/{n} ({n_mort/n:.0%}) "
        f"experienced in-hospital mortality."
    )
