"""
LangChain tool: get_patient_embedding

Returns the 128-d visit embedding and raw GNN prediction scores for all
four clinical tasks.  The model is loaded once at import time (singleton).
"""

from __future__ import annotations
import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.tools import tool

ROOT = Path(__file__).parent.parent.parent.resolve()
DT   = ROOT / "disease-transfer"
sys.path.insert(0, str(DT))


def _load_pkl(path):
    """Pickle loader that does not depend on any train script being importable."""
    import pickle as _pickle
    with open(path, "rb") as f:
        return _pickle.load(f)


_EMBO = Path(__file__).parent.parent / "embeddings"


def _resolve_entity_path() -> str:
    """Read entity_mapping path from model_info.json (written at build time)."""
    info_path = _EMBO / "model_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        return info["entity_path"]
    # Fallback: v2 endocrine mapping (backward compat with old builds)
    return str(DT / "data/graphs/source_endocrine_entity_mapping.pkl")

LOS_BUCKETS = [
    "<1 day", "1 day", "2 days", "3 days", "4 days",
    "5 days", "6 days", "7 days", "8–14 days", "15+ days",
]


class _GNNService:
    """Singleton that holds pre-computed embeddings and task scores."""

    def __init__(self):
        # Load entity mapping for hadm_id lookups
        entity_path = _resolve_entity_path()
        self.entity_mapping = _load_pkl(entity_path)
        self._visit_rev = {v: k for k, v in self.entity_mapping["visit"].items()}

        # Optional model metadata (drug vocab type, etc.)
        info_path = _EMBO / "model_info.json"
        self.model_info: dict = {}
        if info_path.exists():
            self.model_info = json.loads(info_path.read_text())

        # Load pre-built L2-normalised visit embeddings
        emb_path = _EMBO / "visit_embeddings.npy"
        if not emb_path.exists():
            raise FileNotFoundError(
                f"{emb_path} not found — run build_embedding_index.py first."
            )
        self._embeddings: np.ndarray = np.load(str(emb_path))  # [N, 128]

        # Load pre-computed task scores
        scores_path = _EMBO / "visit_scores.pkl"
        if not scores_path.exists():
            raise FileNotFoundError(
                f"{scores_path} not found — run build_embedding_index.py first."
            )
        with open(scores_path, "rb") as f:
            self._scores: dict[str, np.ndarray] = pickle.load(f)

    def get_embedding(self, visit_node_id: int) -> np.ndarray:
        return self._embeddings[visit_node_id]

    def get_scores(self, visit_node_id: int) -> dict[str, Any]:
        """Return cached task scores for a visit node."""
        mort_logits = self._scores["mort_pred"][visit_node_id]   # [2]
        readm_logits = self._scores["readm"][visit_node_id]       # [2]
        los_logits  = self._scores["los"][visit_node_id]          # [10]
        drug_probs  = self._scores["drug_rec"][visit_node_id]     # [4035]

        # Softmax for classification tasks
        def softmax(x):
            e = np.exp(x - x.max())
            return e / e.sum()

        mort_prob  = float(softmax(mort_logits)[1])
        readm_prob = float(softmax(readm_logits)[1])
        los_bucket = int(los_logits.argmax())

        top_k = int(min(20, len(drug_probs)))
        top_ids    = np.argsort(drug_probs)[::-1][:top_k].tolist()
        top_scores = drug_probs[top_ids].tolist()

        return {
            "mort_pred": mort_prob,
            "readm":     readm_prob,
            "los":       los_bucket,
            "drug_rec": {
                "top_drug_ids":    top_ids,
                "top_drug_scores": top_scores,
            },
        }


@lru_cache(maxsize=1)
def _get_service() -> _GNNService:
    return _GNNService()


def _node_id_for_visit(hadm_id: int) -> int | None:
    svc = _get_service()
    return svc.entity_mapping["visit"].get(str(hadm_id))


@tool
def get_patient_embedding(visit_node_id: int) -> dict:
    """
    Return the 128-dimensional GNN embedding for a visit node.

    Args:
        visit_node_id: integer graph node ID for the visit (0-indexed,
                       NOT the MIMIC hadm_id).

    Returns dict with keys:
        embedding   — list of 128 floats (L2-normalised)
        node_id     — echo of input
    """
    svc = _get_service()
    emb = svc.get_embedding(visit_node_id)
    norm = np.linalg.norm(emb) + 1e-9
    return {
        "embedding": (emb / norm).tolist(),
        "node_id":   visit_node_id,
    }


@tool
def get_gnn_scores(visit_node_id: int) -> dict:
    """
    Run all four clinical task heads on the GNN for a visit and return
    raw prediction scores.

    Returns dict with keys:
        mort_prob     — float [0,1], in-hospital mortality probability
        readm_prob    — float [0,1], 30-day readmission probability
        los_bucket    — int 0-9, predicted LOS class
        los_bucket_label — human-readable LOS range string
        top_drug_ids  — list of 20 drug node IDs ranked by score
        top_drug_scores — list of 20 sigmoid scores
    """
    svc = _get_service()
    raw = svc.get_scores(visit_node_id)
    return {
        "mort_prob":        raw.get("mort_pred", 0.0),
        "readm_prob":       raw.get("readm", 0.0),
        "los_bucket":       raw.get("los", 0),
        "los_bucket_label": LOS_BUCKETS[raw.get("los", 0)],
        "top_drug_ids":     raw.get("drug_rec", {}).get("top_drug_ids", []),
        "top_drug_scores":  raw.get("drug_rec", {}).get("top_drug_scores", []),
    }


def hadm_to_node_id(hadm_id: int) -> int | None:
    """Convert MIMIC hadm_id to graph visit node ID."""
    return _node_id_for_visit(hadm_id)
