<div align="center">

# HT-HGNN + LangChain Clinical Decision Support

**A hybrid pipeline combining a Heterogeneous Temporal Hyper-GNN (HT-HGNN) with a LangGraph multi-agent system for clinician-facing risk prediction over MIMIC-III.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.4](https://img.shields.io/badge/PyTorch-2.4-EE4C2C.svg)](https://pytorch.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-1C3A5E.svg)](https://langchain-ai.github.io/langgraph/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## TL;DR

The HT-HGNN gives you accurate risk numbers. The LangChain layer turns them into a
physician-interrogatable clinical report — with rationale, contraindication filtering,
and a self-check QA pass.

```bash
# 1. Build embedding cache (one-time, ~7 min on CPU)
python build_embedding_index.py --version v4

# 2. Generate a clinical report for any visit
ANTHROPIC_API_KEY=sk-ant-... python run_patient.py --visit_node_id 100

# 3. Or run the interactive demo
streamlit run app.py
```

---

## Why this exists

Pure deep-learning models for clinical risk prediction don't ship to clinics. What ships is a
system a physician can **question, override, and document**. This project demonstrates the
pattern in ~1,500 lines:

| Layer                | Role                                                                 |
| -------------------- | -------------------------------------------------------------------- |
| **HT-HGNN encoder**  | Captures graph-structured EHR relationships (diagnoses, drugs, visits, temporal chains) and produces calibrated risk scores. |
| **LangGraph workflow** | Orchestrates four parallel clinical-reasoning agents, then a synthesis + critique pass. |
| **LLM agents**       | Translate scores into natural-language rationale and apply safety filters (drug-drug interactions, calibration contradictions). |

---

## Architecture

```
                        ┌──────────────────┐
                        │  Visit Node ID   │
                        └────────┬─────────┘
                                 ▼
                    ┌────────────────────────┐
                    │  HT-HGNN encoder       │  ← pre-computed once,
                    │  → 128-d embedding     │     cached on disk
                    │  → 4 task heads        │
                    └────────────┬───────────┘
                                 ▼
                    ┌────────────────────────┐
                    │  FAISS retrieval       │  ← top-5 similar
                    │  (cosine over embed)   │     historical patients
                    └────────────┬───────────┘
                                 ▼
                    ┌────────────────────────┐
                    │  Clinical Context      │  ← ICD descriptions +
                    │  Builder               │     drug names + cohort
                    └────────────┬───────────┘
                                 ▼
              ┌──────────────────┴──────────────────┐
              │  LangGraph parallel fan-out (Send)  │
              └──────────────────┬──────────────────┘
                                 ▼
        ┌──────────┬──────────┬──────────┬──────────┐
        ▼          ▼          ▼          ▼          
   Mortality  Readmission   LOS      Drug Rec      
    Agent       Agent      Agent      Agent        
        │          │          │          │          
        └────────────┬───────────────────┘          
                     ▼                              
            ┌──────────────────┐                    
            │  Synthesize      │  ← structured       
            │  clinical note   │     Markdown report 
            └────────┬─────────┘                    
                     ▼                              
            ┌──────────────────┐                    
            │  Critique / QA   │  ← second-pass     
            │  self-check      │     consistency check
            └────────┬─────────┘                    
                     ▼                              
            ┌──────────────────┐                    
            │  Final Report    │                    
            └──────────────────┘                    
```

---

## Results

### Encoder (HT-HGNN v4) test-set AUC

| Task | AUC | Notes |
|------|-----|-------|
| 30-day readmission | **0.802** | DBMTL loss balancing — substantial gain over earlier checkpoints |
| LOS (10-class, weighted OvO) | 0.780 | — |
| Mortality | 0.755 | — |
| Drug recommendation (samples) | **0.949** | 351-class NDC-prefix vocabulary |

_Best epoch 572 / 1000, average AUC across tasks = 0.822._
_Trained on the full MIMIC-III cohort (58,976 visits, 6,984 diagnoses, 4,204 drugs)._

### Orchestration value-add (qualitative)

| Capability | HT-HGNN alone | + LangChain |
|------------|:-------------:|:-----------:|
| Per-task risk score | ✅ | ✅ |
| Natural-language rationale | ❌ | ✅ |
| Drug-drug interaction filter | ❌ | ✅ |
| Calibration-contradiction flagging | ❌ | ✅ |
| Pharmacological class diversity check | ❌ | ✅ |
| Self-check critique pass | ❌ | ✅ |

---

## Prerequisites

| Requirement | Version | Why |
|-------------|---------|-----|
| Python | 3.12 | Match `htgnn_py312` conda env |
| PyTorch | 2.4 + CUDA 12.1 | HT-HGNN inference |
| DGL | 2.1 | Heterogeneous graph operations |
| MIMIC-III access | — | [Credentialed PhysioNet user](https://physionet.org/content/mimiciii/) |
| HT-HGNN checkpoint | — | Trained separately in `../disease-transfer/` |
| Anthropic API key | — | LLM agents — see [`.env.example`](.env.example) |

---

## Setup

```bash
# 1. Clone and enter the project
cd langchain-orchestration

# 2. Install dependencies into the existing GNN conda env
conda activate htgnn_py312
pip install -r requirements.txt

# 3. Set your Anthropic API key
cp .env.example .env
# … then edit .env and paste your sk-ant-... key

# 4. Build the embedding + score cache (one-time, ~7 min on CPU)
python build_embedding_index.py --version v4
```

This produces `embeddings/`:
- `visit_index.faiss` (30 MB) — FAISS index over 58,976 visit embeddings
- `visit_embeddings.npy` (30 MB) — L2-normalised embeddings
- `visit_scores.pkl` (86 MB) — pre-computed scores for all four task heads
- `visit_metadata.pkl` (24 MB) — per-visit EHR snapshots
- `id_maps.pkl` (1 MB) — node-id → readable-name reverse maps
- `model_info.json` — checkpoint provenance

---

## Usage

### Single-patient report

```bash
ANTHROPIC_API_KEY=sk-ant-... python run_patient.py --visit_node_id 100
```

Sample output (truncated):

```markdown
# Clinical Risk Assessment Report

_Generated by Heterogeneous Temporal Hyper-GNN (HT-HGNN) + LangChain multi-agent orchestration._

**Visit:** 100151 (node 100) | **Generated:** 2026-05-23 18:42 UTC

## Risk Summary

| Task | Prediction | Risk Tier |
|------|-----------|-----------|
| In-hospital Mortality | 🟢 LOW (5%) | |
| 30-day Readmission    | 🔴 CRITICAL (83%) | |
| Length of Stay        | 8–14 days [confidence: moderate] | |

...

## Drug Recommendations

| Drug | Score | Class | Rationale |
|------|-------|-------|-----------|
| Insulin (sliding scale) | 0.521 | A10 — Insulin | Endocrine control during admission |
| Lactated Ringers        | 0.505 | V06 — IV fluid | Volume resuscitation per fluid balance |
...

⚠ **Removed (interactions):** warfarin (conflicts with current amiodarone)
```

### Batch evaluation

```bash
# HT-HGNN-only metrics, 200 test visits
python batch_eval.py --n_visits 200 --gnn_only

# Full pipeline with cheaper Haiku model
ANTHROPIC_API_KEY=... python batch_eval.py --n_visits 50 --model claude-haiku-4-5-20251001
```

### Streamlit demo

```bash
ANTHROPIC_API_KEY=... streamlit run app.py
```

Opens an interactive UI: patient selector, EHR snapshot, live workflow run with progress
indicator, color-coded risk badges, tabbed agent outputs, and a downloadable report.

---

## File Structure

```
langchain-orchestration/
├── README.md
├── LICENSE                     ← MIT
├── .env.example                ← required env vars
├── .gitignore                  ← excludes embeddings/*, outputs/, __pycache__
├── requirements.txt
│
├── build_embedding_index.py    ← one-time: HT-HGNN inference → FAISS + score cache
├── run_patient.py              ← CLI: full pipeline for one visit
├── batch_eval.py               ← batch metrics + latency table
├── app.py                      ← Streamlit demo
│
├── tools/                      ← LangChain @tool wrappers
│   ├── gnn_tool.py             ← loads cached HT-HGNN embeddings + scores
│   ├── retrieval_tool.py       ← FAISS similarity search
│   ├── drug_interaction_tool.py ← static DDI table (30+ major pairs)
│   └── drug_class_tool.py      ← ATC pharmacological class lookup
│
├── context/
│   └── clinical_context.py     ← EHR → LLM-readable Markdown block
│
├── agents/                     ← four task-specific reasoning agents
│   ├── mortality_agent.py
│   ├── readmission_agent.py
│   ├── los_agent.py
│   └── drug_rec_agent.py
│
├── graph/                      ← LangGraph orchestration
│   ├── workflow.py             ← StateGraph with parallel fan-out
│   ├── report_synthesis.py     ← template-based clinical note
│   └── critique.py             ← second-pass QA / self-check
│
└── embeddings/                 ← built by build_embedding_index.py (gitignored)
    ├── visit_index.faiss
    ├── visit_embeddings.npy
    ├── visit_scores.pkl
    ├── visit_metadata.pkl
    ├── id_maps.pkl
    └── model_info.json
```

---

## Model versioning

`build_embedding_index.py` supports two HT-HGNN checkpoints via `--version`:

| Version | Cohort | Visits | Drug vocab | Avg AUC |
|---------|--------|-------:|-----------:|--------:|
| `v2`    | Endocrine | 35,606 | 4,035 individual drugs | 0.832 |
| `v4`    | Full MIMIC-III (DBMTL) | 58,976 | 351 NDC prefixes | 0.822 |

The cache writes a `model_info.json` so downstream tools auto-discover the right
entity mapping, drug-vocab interpretation, and patient count. Switch versions with
a single command:

```bash
python build_embedding_index.py --version v2   # endocrine, stronger mortality AUC
python build_embedding_index.py --version v4   # full MIMIC, stronger readmission AUC
```

---

## Limitations

- **Not FDA-cleared / CE-marked.** Research prototype only.
- **Static DDI table.** A production system would query RxNorm / DrugBank / Lexicomp.
- **MIMIC-III only.** Adapting to FHIR R4 / live EHR feeds is a separate engineering effort.
- **Readmission calibration.** The HT-HGNN readmission head shows some calibration drift
  across runs; the critique agent surfaces this to clinicians via the
  `model_calibration_flag` field.
- **Cost.** Each full report makes 5 Claude API calls (4 agents + 1 critique).
  Expect ~$0.02 with Sonnet 4.6 or ~$0.002 with Haiku 4.5 per patient.

---

## License

MIT — see [LICENSE](LICENSE). MIMIC-III data is **not** redistributed and is governed
by the PhysioNet Credentialed Health Data License.

---

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@misc{htgnn_langchain_2026,
  title  = {Hybrid HT-HGNN + LangChain Clinical Decision Support},
  author = {Ahrayas},
  year   = {2026},
  howpublished = {\url{https://github.com/<your-handle>/htgnn-langchain}},
}
```
