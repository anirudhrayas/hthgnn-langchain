"""
Streamlit demo — Heterogeneous Temporal Hyper-GNN (HT-HGNN) + LangChain
                 Clinical Decision Support System

Run:
    conda run -n htgnn_py312 streamlit run app.py

Requires:
    - embeddings/ built by build_embedding_index.py
    - ANTHROPIC_API_KEY set in environment
"""

from __future__ import annotations
import json
import os
import pickle
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="Clinical AI — HT-HGNN + LangChain",
    page_icon="🏥",
    layout="wide",
)

# ── Constants ─────────────────────────────────────────────────────────────────
LOS_LABELS = [
    "<1 day", "1 day", "2 days", "3 days", "4 days",
    "5 days", "6 days", "7 days", "8–14 days", "15+ days",
]

RISK_COLOURS = {
    "low":      "green",
    "moderate": "orange",
    "high":     "red",
    "critical": "#8B0000",
}

MODELS = {
    "Claude Sonnet 4.6 (recommended)": "claude-sonnet-4-6",
    "Claude Haiku 4.5 (faster/cheaper)": "claude-haiku-4-5-20251001",
}


# ── Data loading (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_metadata():
    path = Path(__file__).parent / "embeddings" / "visit_metadata.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def get_workflow():
    from graph.workflow import compile_workflow
    return compile_workflow()


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚕ Clinical AI Settings")

api_key = st.sidebar.text_input(
    "Anthropic API Key",
    value=os.getenv("ANTHROPIC_API_KEY", ""),
    type="password",
    help="Set ANTHROPIC_API_KEY env var or enter here.",
)
if api_key:
    os.environ["ANTHROPIC_API_KEY"] = api_key

model_label = st.sidebar.selectbox("LLM Model", list(MODELS.keys()))
model_id    = MODELS[model_label]

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Architecture**
```
Visit ID
  ↓
HT-HGNN Embedding
  ↓
FAISS Retrieval (similar patients)
  ↓
Clinical Context Builder
  ↓
┌─────────────────┐
│ Mortality Agent │
│ Readmission Agent│
│ LOS Agent       │
│ Drug Rec Agent  │
└─────────────────┘
  ↓
Report Synthesis
  ↓
Critique & QA
```
""")

st.sidebar.markdown("---")
st.sidebar.caption(
    "Encoder: HT-HGNN v4 (avg_AUC=0.822)  \n"
    "Data: MIMIC-III (58,976 visits)  \n"
    "Framework: LangGraph + LangChain"
)

# ── Main content ──────────────────────────────────────────────────────────────
st.title("🏥 Clinical Decision Support — HT-HGNN + LangChain")
st.caption(
    "Hybrid pipeline: Heterogeneous Temporal Hyper-GNN (HT-HGNN) → "
    "LangChain multi-agent reasoning → structured clinical report"
)

metadata = load_metadata()
if metadata is None:
    st.error(
        "Embedding index not found. "
        "Run `python build_embedding_index.py` first."
    )
    st.stop()

# ── Visit selector ────────────────────────────────────────────────────────────
st.subheader("Patient Selection")

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    visit_node_id = st.number_input(
        "Visit Node ID (0–35605)",
        min_value=0,
        max_value=len(metadata) - 1,
        value=100,
        step=1,
    )

# Show EHR snapshot for the selected visit
m = metadata[visit_node_id]
with col2:
    st.metric("HADM_ID", m["hadm_id"])
    st.metric("Prior Visits", m["visit_chain_length"])
with col3:
    st.metric("Diagnoses", len(m["diagnosis_codes"]))
    st.metric("Medications", len(m["medications"]))

# EHR snapshot expander
with st.expander("📋 EHR Snapshot", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Diagnoses (ICD-9)**")
        for d in m["diagnosis_codes"][:10]:
            st.markdown(f"- `{d}`")
    with c2:
        st.markdown("**Medications**")
        for med in m["medications"][:10]:
            st.markdown(f"- {med}")
    with c3:
        st.markdown("**Procedures**")
        for proc in m["procedures"][:10]:
            st.markdown(f"- `{proc}`")

st.markdown("---")

# ── Run workflow ──────────────────────────────────────────────────────────────
run_btn = st.button(
    "▶ Run Clinical Workflow",
    type="primary",
    disabled=not api_key,
)

if not api_key:
    st.info("Enter your Anthropic API key in the sidebar to run the workflow.")

if run_btn:
    from graph.workflow import run_workflow

    progress_container = st.empty()
    with st.status("Running clinical workflow…", expanded=True) as status_box:
        st.write("🔬 Step 1/6 — GNN embedding + prediction…")
        t0 = time.time()

        # Monkey-patch to show step progress (best-effort)
        try:
            final_state = run_workflow(
                visit_node_id = visit_node_id,
                model_name    = model_id,
            )
        except Exception as e:
            st.error(f"Workflow error: {e}")
            st.stop()

        elapsed = time.time() - t0
        status_box.update(
            label=f"✅ Workflow complete ({elapsed:.1f}s)", state="complete"
        )

    # ── Results ───────────────────────────────────────────────────────────
    st.header("📊 Clinical Risk Summary")

    gnn = final_state.get("gnn_scores", {})
    mort_out  = final_state.get("mortality_output")
    readm_out = final_state.get("readmission_output")
    los_out   = final_state.get("los_output")
    drug_out  = final_state.get("drug_rec_output")
    critique  = final_state.get("critique_output")

    # Risk metric cards
    c1, c2, c3, c4 = st.columns(4)

    mort_prob = gnn.get("mort_prob", 0.0)
    readm_prob = gnn.get("readm_prob", 0.0)
    los_bucket = gnn.get("los_bucket", 0)
    mort_tier  = getattr(mort_out,  "risk_tier", "—")
    readm_tier = getattr(readm_out, "risk_tier", "—")

    with c1:
        colour = RISK_COLOURS.get(mort_tier, "gray")
        st.metric("Mortality Risk", f"{mort_prob:.1%}")
        st.markdown(f"<span style='color:{colour}'>**{mort_tier.upper()}**</span>",
                    unsafe_allow_html=True)
    with c2:
        colour = RISK_COLOURS.get(readm_tier, "gray")
        st.metric("30-day Readmission", f"{readm_prob:.1%}")
        st.markdown(f"<span style='color:{colour}'>**{readm_tier.upper()}**</span>",
                    unsafe_allow_html=True)
    with c3:
        los_label = LOS_LABELS[min(los_bucket, len(LOS_LABELS)-1)]
        st.metric("Predicted LOS", los_label)
        conf = getattr(los_out, "confidence", "—")
        st.caption(f"Confidence: {conf}")
    with c4:
        n_drugs = len(getattr(drug_out, "recommended", []))
        n_removed = len(getattr(drug_out, "removed_for_interaction", []))
        st.metric("Drug Recommendations", n_drugs)
        if n_removed:
            st.caption(f"⚠ {n_removed} removed (interactions)")

    st.markdown("---")

    # Critique banner
    if critique:
        severity   = getattr(critique, "severity", "none")
        confidence = getattr(critique, "overall_confidence", "—")
        issues     = getattr(critique, "issues", [])
        crit_summary = getattr(critique, "summary", "")

        if severity == "major":
            st.error(f"⚠ QA Critique: {severity.upper()} issues detected (confidence: {confidence})")
            for issue in issues:
                st.error(f"  - {issue}")
        elif severity == "minor":
            st.warning(f"⚠ QA Critique: minor issues (confidence: {confidence})")
            for issue in issues:
                st.warning(f"  - {issue}")
        else:
            st.success(f"✅ QA Critique: No issues — {crit_summary}")

    # Tabs for each agent
    tab_report, tab_mort, tab_readm, tab_los, tab_drugs = st.tabs([
        "📄 Full Report", "☠ Mortality", "🔄 Readmission", "🕐 LOS", "💊 Drugs"
    ])

    with tab_report:
        report = final_state.get("final_report", "Report not generated.")
        st.markdown(report)
        st.download_button(
            "⬇ Download Report (Markdown)",
            data=report,
            file_name=f"clinical_report_{visit_node_id}.md",
            mime="text/markdown",
        )

    with tab_mort:
        if mort_out:
            st.markdown(f"**Probability:** {mort_prob:.1%} | **Tier:** {mort_tier.upper()}")
            st.markdown("**Primary factors:**")
            for f in getattr(mort_out, "primary_factors", []):
                st.markdown(f"- {f}")
            if getattr(mort_out, "red_flags", []):
                st.warning("Red flags: " + ", ".join(mort_out.red_flags))
            st.markdown(getattr(mort_out, "explanation", ""))
        else:
            st.info("Mortality agent did not produce output.")

    with tab_readm:
        if readm_out:
            st.markdown(f"**Probability:** {readm_prob:.1%} | **Tier:** {readm_tier.upper()}")
            if getattr(readm_out, "model_calibration_flag", False):
                st.warning("⚠ LLM assessment contradicts GNN prediction.")
            st.markdown("**Modifiable factors:**")
            for f in getattr(readm_out, "modifiable_factors", []):
                st.markdown(f"- {f}")
            st.markdown("**Suggested interventions:**")
            for i in getattr(readm_out, "suggested_interventions", []):
                st.markdown(f"- {i}")
            st.markdown(getattr(readm_out, "explanation", ""))
        else:
            st.info("Readmission agent did not produce output.")

    with tab_los:
        if los_out:
            los_range = getattr(los_out, "predicted_range_days", "—")
            plausible = getattr(los_out, "model_plausibility_flag", True)
            st.markdown(f"**Predicted range:** {los_range}")
            if not plausible:
                st.warning("⚠ LLM considers prediction implausible.")
            st.markdown("**Clinical drivers:**")
            for d in getattr(los_out, "clinical_drivers", []):
                st.markdown(f"- {d}")
            res_impl = getattr(los_out, "resource_implications", "")
            if res_impl:
                st.info(f"Resource implications: {res_impl}")
            st.markdown(getattr(los_out, "explanation", ""))
        else:
            st.info("LOS agent did not produce output.")

    with tab_drugs:
        if drug_out:
            recommended = getattr(drug_out, "recommended", [])
            removed_int = getattr(drug_out, "removed_for_interaction", [])
            removed_clin = getattr(drug_out, "removed_for_clinical_reason", [])

            if recommended:
                import pandas as pd
                rows = [{
                    "Drug":    d.name,
                    "Score":   f"{d.score:.3f}",
                    "Class":   d.drug_class,
                    "Rationale": d.rationale,
                } for d in recommended]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

            if removed_int:
                st.warning(f"**Removed (interactions):** {', '.join(removed_int)}")
            if removed_clin:
                st.warning(f"**Removed (clinical):** {', '.join(removed_clin)}")

            st.markdown(getattr(drug_out, "reasoning", ""))
        else:
            st.info("Drug rec agent did not produce output.")

    # Errors
    errors = final_state.get("errors", [])
    if errors:
        with st.expander("⚠ Workflow errors"):
            for e in errors:
                st.error(e)

    st.caption(f"⏱ Total workflow time: {elapsed:.1f}s | Model: {model_id}")
