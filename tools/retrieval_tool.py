"""
LangChain tool: find_similar_patients

FAISS similarity search over pre-built visit embeddings.
The index is loaded once at module import.
"""

from __future__ import annotations
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_core.tools import tool

_EMBO = Path(__file__).parent.parent / "embeddings"


class _RetrievalService:
    def __init__(self):
        index_path = _EMBO / "visit_index.faiss"
        meta_path  = _EMBO / "visit_metadata.pkl"

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. "
                "Run build_embedding_index.py first."
            )

        self.index = faiss.read_index(str(index_path))

        with open(meta_path, "rb") as f:
            self.metadata: list[dict] = pickle.load(f)

        emb_path = _EMBO / "visit_embeddings.npy"
        self.embeddings = np.load(str(emb_path)) if emb_path.exists() else None

    def search(self, visit_node_id: int, k: int = 5) -> list[dict[str, Any]]:
        if self.embeddings is None:
            raise RuntimeError("visit_embeddings.npy not found — rebuild index.")

        query = self.embeddings[visit_node_id : visit_node_id + 1].astype(np.float32)
        # Exclude the query itself; fetch k+1 then drop self
        distances, indices = self.index.search(query, k + 1)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == visit_node_id:
                continue
            if len(results) >= k:
                break
            m = self.metadata[idx]
            results.append({
                "node_id":          m["node_id"],
                "hadm_id":          m["hadm_id"],
                "similarity":       float(dist),
                "admit_time":       m["admit_time"],
                "mort_label":       m["mort_label"],
                "readm_label":      m["readm_label"],
                "los_label":        m["los_label"],
                "n_diagnoses":      len(m["diagnosis_codes"]),
                "n_medications":    len(m["medications"]),
                "visit_chain_length": m["visit_chain_length"],
                "diagnosis_codes":  m["diagnosis_codes"][:5],   # top-5 for context
                "medications":      m["medications"][:5],
            })
        return results


@lru_cache(maxsize=1)
def _get_service() -> _RetrievalService:
    return _RetrievalService()


@tool
def find_similar_patients(visit_node_id: int, k: int = 5) -> dict:
    """
    Find the K most similar historical patient visits using FAISS cosine
    similarity over pre-built HT-HGNN embeddings.

    Args:
        visit_node_id: graph node ID of the query visit
        k:            number of similar patients to return (default 5)

    Returns dict with:
        similar_patients — list of dicts, each with node_id, hadm_id,
                           similarity, clinical labels, and top diagnoses
        cohort_summary   — text summary of mortality/readmission rates
                           in the retrieved cohort (for LLM context)
    """
    svc = _get_service()
    results = svc.search(visit_node_id, k=k)

    if not results:
        return {"similar_patients": [], "cohort_summary": "No similar patients found."}

    mort_rate  = sum(r["mort_label"] == 1 for r in results) / len(results)
    readm_rate = sum(r["readm_label"] == 1 for r in results) / len(results)
    avg_los    = sum(r["los_label"] for r in results if r["los_label"] >= 0)
    avg_los   /= max(1, sum(1 for r in results if r["los_label"] >= 0))

    LOS_LABELS = [
        "<1d", "1d", "2d", "3d", "4d", "5d", "6d", "7d", "8–14d", "15+d"
    ]

    summary_lines = [
        f"Retrieved {len(results)} similar patients:",
        f"  In-hospital mortality rate: {mort_rate:.0%}",
        f"  30-day readmission rate:    {readm_rate:.0%}",
        f"  Average LOS class:          {LOS_LABELS[int(avg_los)]} (bucket {avg_los:.1f})",
    ]
    for i, r in enumerate(results, 1):
        diag_str = ", ".join(r["diagnosis_codes"][:3]) or "N/A"
        summary_lines.append(
            f"  Patient {i}: mort={r['mort_label']}, readm={r['readm_label']}, "
            f"LOS={LOS_LABELS[r['los_label']] if r['los_label'] >= 0 else '?'}, "
            f"diagnoses=[{diag_str}]"
        )

    return {
        "similar_patients": results,
        "cohort_summary":   "\n".join(summary_lines),
    }


def get_metadata(visit_node_id: int) -> dict:
    """Return full metadata for a single visit node (not a LangChain tool)."""
    svc = _get_service()
    return svc.metadata[visit_node_id]
