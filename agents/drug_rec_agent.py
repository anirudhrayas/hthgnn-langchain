"""
Drug recommendation reasoning agent.

Takes HT-HGNN top-K drug recommendations, runs interaction check +
class diversity analysis, then uses an LLM to produce a curated,
annotated final drug list with clinical rationale.

This is the most Tempus-relevant agent: it demonstrates that a pure
ML recommendation pipeline can be made production-safe by layering
a clinical reasoning / safety-check step on top.
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))
from tools.drug_interaction_tool import check_drug_interactions
from tools.drug_class_tool import get_drug_classes

SYSTEM_PROMPT = """You are a clinical pharmacist reviewing a machine-learning drug recommendation list for a hospitalised patient.

You will be given:
1. A patient's clinical profile (diagnoses, current medications, procedures)
2. A ranked list of drug recommendations from a Heterogeneous Temporal Hyper-GNN (HT-HGNN) model (with sigmoid confidence scores)
3. Drug-drug interaction warnings for the recommended list
4. The pharmacological class distribution of the recommendations

Your task:
1. Remove any drugs that have MAJOR or MODERATE interaction warnings with the patient's CURRENT medications
2. Remove drugs that are clinically inappropriate given the patient's diagnoses
3. Provide a final curated list of ≤10 recommended drugs
4. For each recommended drug, provide a 1-sentence clinical rationale
5. Explain which drugs were removed and why

Be conservative: patient safety takes priority over recommendation completeness.
Do not add drugs not in the provided list.
Cite specific diagnoses or interactions when explaining removals."""

USER_TEMPLATE = """## Patient Clinical Profile
{context_block}

## HT-HGNN Drug Recommendations (top {n_drugs} by sigmoid score)
{drug_list}

## Drug-Drug Interaction Check
{interaction_report}

## Pharmacological Class Distribution
{class_report}

Please provide a curated, safe final drug recommendation list with clinical rationale."""


class DrugItem(BaseModel):
    name: str = Field(description="Drug name")
    score: float = Field(description="HT-HGNN sigmoid score [0–1]")
    rationale: str = Field(description="1-sentence clinical rationale for this recommendation")
    drug_class: str = Field(description="ATC pharmacological class")


class DrugRecOutput(BaseModel):
    recommended: list[DrugItem] = Field(
        description="Curated list of recommended drugs (≤10) after safety filtering"
    )
    removed_for_interaction: list[str] = Field(
        description="Drug names removed due to interaction warnings",
        default_factory=list,
    )
    removed_for_clinical_reason: list[str] = Field(
        description="Drug names removed due to clinical inappropriateness",
        default_factory=list,
    )
    n_raw_recommendations: int = Field(
        description="Number of drugs in the original HT-HGNN list before filtering"
    )
    n_interactions_detected: int = Field(
        description="Number of drug-drug interaction pairs flagged"
    )
    reasoning: str = Field(
        description="2–3 sentence summary of the curation process and key safety decisions"
    )


def _resolve_drug_names(
    top_drug_ids: list[int],
    top_drug_scores: list[float],
    id_maps: dict,
    metadata: dict,
) -> list[tuple[str, float]]:
    """Map drug-head indices to readable names; skip drugs already prescribed.

    Uses id_maps['drug_head'] (head index -> readable name) which
    build_embedding_index.py builds for both v2 (drug_node_id) and v4
    (NDC prefix -> representative drug name) vocabularies.
    """
    drug_head_map = id_maps.get("drug_head") or id_maps.get("drug", {})
    current_meds = set(m.lower() for m in metadata.get("medications", []))
    named = []
    for drug_id, score in zip(top_drug_ids, top_drug_scores):
        name = drug_head_map.get(drug_id, f"drug_idx_{drug_id}")
        # Skip if any current med substring matches the recommended cluster
        lower_name = name.lower()
        if any(med in lower_name or lower_name.startswith(med) for med in current_meds if med):
            continue
        named.append((name, score))
    return named


def build_drug_rec_chain(model: str = "claude-sonnet-4-6", temperature: float = 0.1):
    llm = ChatAnthropic(model=model, temperature=temperature)
    structured = llm.with_structured_output(DrugRecOutput)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE),
    ])
    return prompt | structured


def run_drug_rec_agent(
    context_block: str,
    gnn_scores: dict,
    id_maps: dict,
    visit_metadata: dict,
    model: str = "claude-sonnet-4-6",
) -> DrugRecOutput:
    top_drug_ids    = gnn_scores.get("top_drug_ids", [])[:20]
    top_drug_scores = gnn_scores.get("top_drug_scores", [])[:20]

    named_drugs = _resolve_drug_names(top_drug_ids, top_drug_scores, id_maps, visit_metadata)

    if not named_drugs:
        return DrugRecOutput(
            recommended=[],
            n_raw_recommendations=0,
            n_interactions_detected=0,
            reasoning="No drug recommendations produced by the HT-HGNN model.",
        )

    drug_names = [name for name, _ in named_drugs]

    # Run interaction check (call tool directly — we are inside the agent)
    interaction_result = check_drug_interactions.invoke({"drug_names": drug_names})
    class_result       = get_drug_classes.invoke({"drug_names": drug_names})

    # Format drug list for prompt
    drug_list_str = "\n".join(
        f"  {i+1}. {name} (score: {score:.3f})"
        for i, (name, score) in enumerate(named_drugs)
    )

    # Format interaction report
    interactions = interaction_result.get("interactions", [])
    flagged      = interaction_result.get("flagged_drugs", [])
    if interactions:
        interaction_str = (
            f"{len(interactions)} interaction(s) detected, "
            f"{len(flagged)} drug(s) involved:\n"
            + "\n".join(f"  - {w}" for w in interactions)
        )
    else:
        interaction_str = "No interactions detected in the recommendation list."

    # Format class report
    class_counts = class_result.get("class_counts", {})
    diversity    = class_result.get("diversity_score", 0.0)
    class_str = (
        f"Diversity score: {diversity:.2f} ({len(class_counts)} unique classes)\n"
        + "\n".join(f"  {cls}: {cnt} drug(s)" for cls, cnt in class_counts.items())
    )

    chain  = build_drug_rec_chain(model=model)
    result = chain.invoke({
        "context_block":     context_block,
        "n_drugs":           len(named_drugs),
        "drug_list":         drug_list_str,
        "interaction_report": interaction_str,
        "class_report":      class_str,
    })
    result.n_raw_recommendations  = len(named_drugs)
    result.n_interactions_detected = len(interactions)
    return result
