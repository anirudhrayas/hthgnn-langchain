"""
LangGraph StateGraph — Clinical Decision Support Workflow

Architecture:
  embed → retrieve → context → [mortality, readmission, los, drug_rec] → synthesize → critique → END

The four task agents run concurrently via the Send() API.
"""

from __future__ import annotations
import os
import sys
import time
import pickle
from pathlib import Path
from typing import Annotated, Any, Literal

import operator

from langgraph.graph import StateGraph, END
from langgraph.types import Send
from typing_extensions import TypedDict

sys.path.insert(0, str(Path(__file__).parent.parent))

from context.clinical_context import build_context_block, build_context_dict
from agents.mortality_agent import run_mortality_agent, MortalityOutput
from agents.readmission_agent import run_readmission_agent, ReadmissionOutput
from agents.los_agent import run_los_agent, LOSOutput
from agents.drug_rec_agent import run_drug_rec_agent, DrugRecOutput
from graph.report_synthesis import synthesize_report
from graph.critique import run_critique, CritiqueOutput

_EMBO = Path(__file__).parent.parent / "embeddings"

DEFAULT_MODEL = os.getenv("CLINICAL_LLM_MODEL", "claude-sonnet-4-6")


# ── State ─────────────────────────────────────────────────────────────────────

class ClinicalWorkflowState(TypedDict, total=False):
    # Inputs
    visit_node_id: int
    model_name: str

    # Phase 1: GNN
    embedding: list[float]
    gnn_scores: dict[str, Any]

    # Phase 2: Retrieval
    similar_patients: list[dict]
    cohort_summary: str

    # Phase 3: Context
    context_block: str
    context_dict: dict[str, Any]

    # Phase 4: Task agents (populated by parallel fan-out)
    mortality_output: MortalityOutput | None
    readmission_output: ReadmissionOutput | None
    los_output: LOSOutput | None
    drug_rec_output: DrugRecOutput | None

    # Phase 5: Synthesis + critique
    final_report: str | None
    critique_output: CritiqueOutput | None

    # Metadata — use Annotated[list, operator.add] so parallel branches merge correctly
    elapsed_seconds: float
    errors: Annotated[list[str], operator.add]


# ── Node functions ─────────────────────────────────────────────────────────────

def node_embed(state: ClinicalWorkflowState) -> dict:
    """Run HT-HGNN encoder; return embedding + all-task prediction scores."""
    from tools.gnn_tool import _get_service, LOS_BUCKETS

    visit_node_id = state["visit_node_id"]
    t0 = time.time()

    svc = _get_service()
    emb = svc.get_embedding(visit_node_id).tolist()
    raw = svc.get_scores(visit_node_id)

    gnn_scores = {
        "mort_prob":        raw.get("mort_pred", 0.0),
        "readm_prob":       raw.get("readm", 0.0),
        "los_bucket":       raw.get("los", 0),
        "los_bucket_label": LOS_BUCKETS[raw.get("los", 0)],
        "top_drug_ids":     raw.get("drug_rec", {}).get("top_drug_ids", []),
        "top_drug_scores":  raw.get("drug_rec", {}).get("top_drug_scores", []),
    }

    return {
        "embedding":   emb,
        "gnn_scores":  gnn_scores,
        "elapsed_seconds": time.time() - t0,
        "errors": [],
    }


def node_retrieve(state: ClinicalWorkflowState) -> dict:
    """FAISS similarity search for similar patients."""
    from tools.retrieval_tool import _get_service as retrieval_svc

    visit_node_id = state["visit_node_id"]
    svc = retrieval_svc()
    results = svc.search(visit_node_id, k=5)

    n = len(results)
    if n == 0:
        cohort_summary = "No similar patients retrieved."
    else:
        n_mort  = sum(1 for r in results if r.get("mort_label") == 1)
        n_readm = sum(1 for r in results if r.get("readm_label") == 1)
        cohort_summary = (
            f"{n} similar patients retrieved. "
            f"Mortality rate: {n_mort/n:.0%}. "
            f"Readmission rate: {n_readm/n:.0%}."
        )

    return {"similar_patients": results, "cohort_summary": cohort_summary}


def node_context(state: ClinicalWorkflowState) -> dict:
    """Build structured EHR context block for LLM injection."""
    visit_node_id   = state["visit_node_id"]
    gnn_scores      = state["gnn_scores"]
    similar_patients = state.get("similar_patients", [])

    context_block = build_context_block(visit_node_id, gnn_scores, similar_patients)
    context_dict  = build_context_dict(visit_node_id, gnn_scores, similar_patients)
    return {"context_block": context_block, "context_dict": context_dict}


def _fan_out_tasks(state: ClinicalWorkflowState) -> list[Send]:
    """Route to all four task agents in parallel."""
    tasks = ["mortality", "readmission", "los", "drug_rec"]
    return [Send(f"task_{t}", state) for t in tasks]


def node_mortality(state: ClinicalWorkflowState) -> dict:
    model = state.get("model_name", DEFAULT_MODEL)
    try:
        out = run_mortality_agent(
            context_block    = state["context_block"],
            gnn_scores       = state["gnn_scores"],
            similar_patients = state.get("similar_patients", []),
            model            = model,
        )
        return {"mortality_output": out}
    except Exception as e:
        return {"errors": state.get("errors", []) + [f"mortality: {e}"]}


def node_readmission(state: ClinicalWorkflowState) -> dict:
    model = state.get("model_name", DEFAULT_MODEL)
    try:
        chain_len = state.get("context_dict", {}).get("visit_chain_length", 0)
        out = run_readmission_agent(
            context_block      = state["context_block"],
            gnn_scores         = state["gnn_scores"],
            similar_patients   = state.get("similar_patients", []),
            visit_chain_length = chain_len,
            model              = model,
        )
        return {"readmission_output": out}
    except Exception as e:
        return {"errors": state.get("errors", []) + [f"readmission: {e}"]}


def node_los(state: ClinicalWorkflowState) -> dict:
    model = state.get("model_name", DEFAULT_MODEL)
    try:
        out = run_los_agent(
            context_block    = state["context_block"],
            gnn_scores       = state["gnn_scores"],
            similar_patients = state.get("similar_patients", []),
            model            = model,
        )
        return {"los_output": out}
    except Exception as e:
        return {"errors": state.get("errors", []) + [f"los: {e}"]}


def node_drug_rec(state: ClinicalWorkflowState) -> dict:
    model = state.get("model_name", DEFAULT_MODEL)
    try:
        id_maps_path = _EMBO / "id_maps.pkl"
        id_maps = {}
        if id_maps_path.exists():
            with open(id_maps_path, "rb") as f:
                id_maps = pickle.load(f)

        visit_metadata = state.get("context_dict", {})

        out = run_drug_rec_agent(
            context_block  = state["context_block"],
            gnn_scores     = state["gnn_scores"],
            id_maps        = id_maps,
            visit_metadata = visit_metadata,
            model          = model,
        )
        return {"drug_rec_output": out}
    except Exception as e:
        return {"errors": state.get("errors", []) + [f"drug_rec: {e}"]}


def node_synthesize(state: ClinicalWorkflowState) -> dict:
    report = synthesize_report(
        visit_node_id    = state["visit_node_id"],
        context_dict     = state.get("context_dict", {}),
        mortality_output = state.get("mortality_output"),
        readmission_output = state.get("readmission_output"),
        los_output       = state.get("los_output"),
        drug_rec_output  = state.get("drug_rec_output"),
    )
    return {"final_report": report}


def node_critique(state: ClinicalWorkflowState) -> dict:
    model = state.get("model_name", DEFAULT_MODEL)
    critique = run_critique(
        final_report     = state.get("final_report", ""),
        context_dict     = state.get("context_dict", {}),
        mortality_output = state.get("mortality_output"),
        readmission_output = state.get("readmission_output"),
        drug_rec_output  = state.get("drug_rec_output"),
        model            = model,
    )
    return {"critique_output": critique}


# ── Graph construction ─────────────────────────────────────────────────────────

def build_workflow() -> StateGraph:
    g = StateGraph(ClinicalWorkflowState)

    # Core pipeline
    g.add_node("embed",      node_embed)
    g.add_node("retrieve",   node_retrieve)
    g.add_node("context",    node_context)

    # Parallel task agents
    g.add_node("task_mortality",   node_mortality)
    g.add_node("task_readmission", node_readmission)
    g.add_node("task_los",         node_los)
    g.add_node("task_drug_rec",    node_drug_rec)

    # Synthesis + critique
    g.add_node("synthesize", node_synthesize)
    g.add_node("critique",   node_critique)

    # Edges: linear pipeline up to context
    g.set_entry_point("embed")
    g.add_edge("embed",    "retrieve")
    g.add_edge("retrieve", "context")

    # Parallel fan-out: context → all 4 task agents simultaneously
    g.add_conditional_edges("context", _fan_out_tasks)

    # All task agents converge on synthesize
    for task in ["task_mortality", "task_readmission", "task_los", "task_drug_rec"]:
        g.add_edge(task, "synthesize")

    # Synthesis → critique → END
    g.add_edge("synthesize", "critique")
    g.add_edge("critique",   END)

    return g


def compile_workflow():
    return build_workflow().compile()


# Module-level compiled workflow (lazy — built on first use)
_compiled = None


def get_workflow():
    global _compiled
    if _compiled is None:
        _compiled = compile_workflow()
    return _compiled


def run_workflow(
    visit_node_id: int,
    model_name: str = DEFAULT_MODEL,
) -> ClinicalWorkflowState:
    """Run the full clinical workflow for a single visit."""
    wf = get_workflow()
    initial_state: ClinicalWorkflowState = {
        "visit_node_id": visit_node_id,
        "model_name":    model_name,
        "errors":        [],
    }
    final_state = wf.invoke(initial_state)
    return final_state
