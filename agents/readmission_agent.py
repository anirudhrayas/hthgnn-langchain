"""
30-day readmission reasoning agent.

The Heterogeneous Temporal Hyper-GNN readmission head has known
calibration sensitivity (F1 swings across runs).  This agent adds
particular value: it can flag cases where the model says "low risk"
but the clinical profile disagrees.
"""

from __future__ import annotations
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """You are a hospitalist physician conducting a readmission risk assessment at discharge planning.

You will be given:
1. A structured EHR snapshot for a patient about to be discharged
2. A model-predicted 30-day readmission probability from a clinical AI system

Your task:
- Identify modifiable risk factors that could be addressed before discharge
- Suggest specific actionable interventions to reduce readmission risk
- Flag any contradictions: e.g. the model says low risk but the patient has
  frequent prior admissions, complex polypharmacy, or poorly controlled chronic disease
- Write a concise (2–3 sentence) discharge-planning narrative

Focus on: social determinants of health, medication adherence, follow-up care gaps,
and disease severity.  Be specific — cite actual diagnoses and medications."""

USER_TEMPLATE = """## Patient Clinical Profile
{context_block}

## Model Prediction
Predicted 30-day readmission probability: **{readm_prob:.1%}** (model tier: {readm_tier})
Prior visits in patient record: {prior_visits}

## Similar Historical Patients
{cohort_summary}

Please provide a structured readmission risk assessment and discharge planning recommendations."""


class ReadmissionOutput(BaseModel):
    risk_probability: float = Field(
        description="Pass-through of HT-HGNN readmission probability [0.0–1.0]"
    )
    risk_tier: Literal["low", "moderate", "high", "critical"] = Field(
        description="Clinical risk tier"
    )
    modifiable_factors: list[str] = Field(
        description="1–4 modifiable risk factors that could reduce readmission risk",
    )
    suggested_interventions: list[str] = Field(
        description="Concrete discharge-planning actions, e.g. medication reconciliation, follow-up scheduling",
    )
    model_calibration_flag: bool = Field(
        description="True if the LLM assessment contradicts the model prediction (e.g. model=low but profile=high)"
    )
    explanation: str = Field(
        description="2–3 sentence clinical discharge-planning narrative"
    )


def _tier(prob: float) -> str:
    if prob < 0.10:
        return "low"
    if prob < 0.30:
        return "moderate"
    if prob < 0.60:
        return "high"
    return "critical"


def build_readmission_chain(model: str = "claude-sonnet-4-6", temperature: float = 0.1):
    llm = ChatAnthropic(model=model, temperature=temperature)
    structured = llm.with_structured_output(ReadmissionOutput)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE),
    ])
    return prompt | structured


def run_readmission_agent(
    context_block: str,
    gnn_scores: dict,
    similar_patients: list[dict],
    visit_chain_length: int = 0,
    model: str = "claude-sonnet-4-6",
) -> ReadmissionOutput:
    readm_prob = gnn_scores.get("readm_prob", 0.0)
    cohort_summary = _build_cohort_summary(similar_patients)

    chain = build_readmission_chain(model=model)
    result = chain.invoke({
        "context_block":  context_block,
        "readm_prob":     readm_prob,
        "readm_tier":     _tier(readm_prob),
        "prior_visits":   visit_chain_length,
        "cohort_summary": cohort_summary,
    })
    result.risk_probability = readm_prob
    result.risk_tier = _tier(readm_prob)
    return result


def _build_cohort_summary(similar_patients: list[dict]) -> str:
    if not similar_patients:
        return "No similar patients available for comparison."
    n = len(similar_patients)
    n_readm = sum(1 for p in similar_patients if p.get("readm_label") == 1)
    return (
        f"{n} similar patients: {n_readm}/{n} ({n_readm/n:.0%}) "
        f"were readmitted within 30 days."
    )
