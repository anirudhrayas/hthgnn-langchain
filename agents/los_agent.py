"""
Length-of-stay reasoning agent.

The Heterogeneous Temporal Hyper-GNN outputs a 10-class LOS bucket
(0=<1d, ..., 9=15+d).  The LLM interprets the bucket, explains
clinical drivers, and provides resource/bed-planning implications.
"""

from __future__ import annotations
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

LOS_LABELS = [
    "<1 day", "1 day", "2 days", "3 days", "4 days",
    "5 days", "6 days", "7 days", "8–14 days", "15+ days",
]

SYSTEM_PROMPT = """You are a hospital operations physician reviewing a length-of-stay prediction for capacity planning.

You will be given:
1. A patient's clinical profile (diagnoses, medications, procedures)
2. A model-predicted LOS class (0–9, corresponding to <1 day through 15+ days)

Your task:
- Explain the 2–3 clinical factors most likely driving this LOS prediction
- Describe the resource implications (ICU vs ward, allied health involvement, discharge complexity)
- Flag if the predicted LOS seems inconsistent with the clinical profile
- Write a concise (2–3 sentence) operational narrative

Be specific about which diagnoses or procedures are associated with prolonged stays.
Do not confabulate clinical details not present in the profile."""

USER_TEMPLATE = """## Patient Clinical Profile
{context_block}

## Model Prediction
Predicted LOS class: **{los_bucket}** → **{los_label}**
(Scale: 0=<1 day, 1=1 day, 2=2 days, 3=3 days, 4=4 days, 5=5 days,
 6=6 days, 7=7 days, 8=8–14 days, 9=15+ days)

## Similar Historical Patients
Average LOS bucket in similar cohort: {avg_cohort_los:.1f}

Please provide a structured length-of-stay analysis and resource planning assessment."""


class LOSOutput(BaseModel):
    predicted_bucket: int = Field(
        description="HT-HGNN predicted LOS bucket [0–9]"
    )
    predicted_range_days: str = Field(
        description="Human-readable LOS range string, e.g. '8–14 days'"
    )
    confidence: Literal["high", "moderate", "low"] = Field(
        description="LLM confidence in the prediction given the clinical profile"
    )
    clinical_drivers: list[str] = Field(
        description="2–3 clinical factors most associated with this LOS prediction"
    )
    resource_implications: str = Field(
        description="Bed type, allied health, discharge complexity implications (1–2 sentences)"
    )
    model_plausibility_flag: bool = Field(
        description="True if LOS prediction is plausible given the clinical profile"
    )
    explanation: str = Field(
        description="2–3 sentence operational LOS narrative"
    )


def build_los_chain(model: str = "claude-sonnet-4-6", temperature: float = 0.1):
    llm = ChatAnthropic(model=model, temperature=temperature)
    structured = llm.with_structured_output(LOSOutput)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE),
    ])
    return prompt | structured


def run_los_agent(
    context_block: str,
    gnn_scores: dict,
    similar_patients: list[dict],
    model: str = "claude-sonnet-4-6",
) -> LOSOutput:
    los_bucket = gnn_scores.get("los_bucket", 0)
    los_label  = LOS_LABELS[min(los_bucket, len(LOS_LABELS) - 1)]

    avg_los = 0.0
    if similar_patients:
        valid = [p["los_label"] for p in similar_patients if p.get("los_label", -1) >= 0]
        avg_los = sum(valid) / max(1, len(valid))

    chain = build_los_chain(model=model)
    result = chain.invoke({
        "context_block":   context_block,
        "los_bucket":      los_bucket,
        "los_label":       los_label,
        "avg_cohort_los":  avg_los,
    })
    result.predicted_bucket      = los_bucket
    result.predicted_range_days  = los_label
    return result
