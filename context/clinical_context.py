"""
clinical_context.py — Build a structured, LLM-readable EHR context block
from MIMIC-III graph metadata + similar-patient retrieval results.
"""

from __future__ import annotations
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

_EMBO = Path(__file__).parent.parent / "embeddings"

LOS_LABELS = [
    "<1 day", "1 day", "2 days", "3 days", "4 days",
    "5 days", "6 days", "7 days", "8–14 days", "15+ days",
]

RISK_TIERS = {
    (0.0, 0.10): "low",
    (0.10, 0.30): "moderate",
    (0.30, 0.60): "high",
    (0.60, 1.01): "critical",
}


def _tier(prob: float) -> str:
    for (lo, hi), label in RISK_TIERS.items():
        if lo <= prob < hi:
            return label
    return "critical"


@lru_cache(maxsize=1)
def _load_metadata() -> list[dict]:
    path = _EMBO / "visit_metadata.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"visit_metadata.pkl not found at {path}. "
            "Run build_embedding_index.py first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _load_id_maps() -> dict:
    path = _EMBO / "id_maps.pkl"
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)


def build_context_block(
    visit_node_id: int,
    gnn_scores: dict[str, Any],
    similar_patients: list[dict],
) -> str:
    """
    Build a Markdown-formatted clinical context block ready for LLM injection.

    Args:
        visit_node_id:    graph node ID
        gnn_scores:       output of get_gnn_scores tool
        similar_patients: list of similar patient dicts from find_similar_patients

    Returns:
        Markdown string suitable for injection into a system or user prompt.
    """
    metadata = _load_metadata()
    id_maps  = _load_id_maps()

    if visit_node_id >= len(metadata):
        raise ValueError(f"visit_node_id {visit_node_id} out of range ({len(metadata)} visits)")

    m = metadata[visit_node_id]

    # Drug-head map: index into GNN drug_rec output -> readable drug name(s).
    # v2 uses individual drug_node_ids; v4 uses 4-char NDC prefixes that group
    # multiple drugs.  build_embedding_index.py resolves both into id_maps['drug_head'].
    drug_head_map = id_maps.get("drug_head") or id_maps.get("drug", {})

    # ── Resolve top-K drug names from GNN drug_rec scores ──────────────────
    top_drug_ids    = gnn_scores.get("top_drug_ids", [])
    top_drug_scores = gnn_scores.get("top_drug_scores", [])
    top_drugs_named = []
    for drug_id, score in zip(top_drug_ids, top_drug_scores):
        name = drug_head_map.get(drug_id, f"drug_idx_{drug_id}")
        top_drugs_named.append((name, score))

    # ── GNN prediction summary ─────────────────────────────────────────────
    mort_prob  = gnn_scores.get("mort_prob", 0.0)
    readm_prob = gnn_scores.get("readm_prob", 0.0)
    los_bucket = gnn_scores.get("los_bucket", 0)

    mort_tier  = _tier(mort_prob)
    readm_tier = _tier(readm_prob)
    los_label  = LOS_LABELS[min(los_bucket, len(LOS_LABELS) - 1)]

    # ── Similar patient cohort summary ─────────────────────────────────────
    if similar_patients:
        n_mort  = sum(1 for p in similar_patients if p.get("mort_label") == 1)
        n_readm = sum(1 for p in similar_patients if p.get("readm_label") == 1)
        cohort_mort  = n_mort  / len(similar_patients)
        cohort_readm = n_readm / len(similar_patients)
        cohort_str = (
            f"{len(similar_patients)} similar patients retrieved from training cohort. "
            f"Historical mortality rate: {cohort_mort:.0%}. "
            f"Historical 30-day readmission rate: {cohort_readm:.0%}."
        )
    else:
        cohort_str = "No similar patients retrieved."

    # ── Assemble the Markdown block ────────────────────────────────────────
    diag_list  = "\n".join(f"  - {d}" for d in m["diagnosis_codes"][:15]) or "  - None recorded"
    med_list   = "\n".join(f"  - {d}" for d in m["medications"][:10]) or "  - None recorded"
    proc_list  = "\n".join(f"  - {d}" for d in m["procedures"][:10]) or "  - None recorded"
    drug_rec_list = "\n".join(
        f"  - {name} (score: {score:.3f})"
        for name, score in top_drugs_named[:10]
    ) or "  - None"

    block = f"""## Clinical Context — Visit Node {visit_node_id} (HADM_ID: {m['hadm_id']})

### Patient Demographics & Temporal Context
- Admission time (normalised, 0=earliest in cohort, 1=latest): {m['admit_time']:.4f}
- Number of prior visits in patient record: {m['visit_chain_length']}

### Active Diagnoses (ICD-9 codes)
{diag_list}

### Current Medications (prescribed this visit)
{med_list}

### Procedures Performed
{proc_list}

### HT-HGNN Model Predictions
| Task | Score | Risk Tier |
|------|-------|-----------|
| In-hospital mortality | {mort_prob:.1%} | **{mort_tier.upper()}** |
| 30-day readmission    | {readm_prob:.1%} | **{readm_tier.upper()}** |
| Predicted LOS         | {los_label} (bucket {los_bucket}) | — |

### HT-HGNN Top-10 Drug Recommendations (by sigmoid score)
{drug_rec_list}

### Similar Patient Cohort
{cohort_str}
"""
    return block.strip()


def build_context_dict(
    visit_node_id: int,
    gnn_scores: dict[str, Any],
    similar_patients: list[dict],
) -> dict[str, Any]:
    """Return the same data as a structured dict (for programmatic access)."""
    metadata = _load_metadata()
    id_maps  = _load_id_maps()
    m        = metadata[visit_node_id]
    drug_head_map = id_maps.get("drug_head") or id_maps.get("drug", {})

    top_drug_ids    = gnn_scores.get("top_drug_ids", [])
    top_drug_scores = gnn_scores.get("top_drug_scores", [])
    top_drugs_named = [
        {"name": drug_head_map.get(did, f"drug_idx_{did}"), "score": float(sc)}
        for did, sc in zip(top_drug_ids, top_drug_scores)
    ]

    return {
        "visit_node_id":          visit_node_id,
        "hadm_id":                m["hadm_id"],
        "admit_time_normalized":  m["admit_time"],
        "diagnosis_codes":        m["diagnosis_codes"],
        "medications":            m["medications"],
        "procedures":             m["procedures"],
        "visit_chain_length":     m["visit_chain_length"],
        "mort_prob":              gnn_scores.get("mort_prob", 0.0),
        "readm_prob":             gnn_scores.get("readm_prob", 0.0),
        "los_bucket":             gnn_scores.get("los_bucket", 0),
        "los_label":              LOS_LABELS[gnn_scores.get("los_bucket", 0)],
        "top_drugs":              top_drugs_named,
        "similar_patients":       similar_patients,
    }
