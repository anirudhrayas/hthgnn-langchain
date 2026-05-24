"""
Build FAISS embedding index from a trained HT-HGNN checkpoint.

Run from the langchain-orchestration/ directory:
    conda run -n htgnn_py312 python build_embedding_index.py --version v4   (default)
    conda run -n htgnn_py312 python build_embedding_index.py --version v2

Outputs (in embeddings/):
    visit_index.faiss      — FAISS IndexFlatIP (cosine after L2 norm)
    visit_embeddings.npy   — L2-normalised visit embeddings [N, 128]
    visit_scores.pkl       — per-visit logits for all four tasks
    visit_metadata.pkl     — list of dicts per visit (ICD codes, drugs, ...)
    drug_embeddings.pkl    — drug node embeddings for rec diversity
    id_maps.pkl            — reverse maps: node_id -> readable code/name
    prev_visits.pkl        — temporal predecessor map (for cached forward pass)
    model_info.json        — version, checkpoint path, drug vocab type, etc.
"""

import argparse
import os, sys, pickle, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import faiss
import torch

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.resolve()
DT   = ROOT / "disease-transfer"
sys.path.insert(0, str(DT))

# ── Model presets ─────────────────────────────────────────────────────────────
MODEL_PRESETS = {
    # v2: endocrine cohort, 35,606 visits, drug head over 4,035 individual drugs
    "v2": dict(
        version_name    = "v2",
        train_module    = "train_mt_v2",
        graph_path      = str(DT / "data/graphs/source_endocrine_clique_graph.pkl"),
        labels_path     = str(DT / "data/graphs/source_endocrine_labels.pkl"),
        entity_path     = str(DT / "data/graphs/source_endocrine_entity_mapping.pkl"),
        model_path      = str(DT / "outputs/hthgnn_endocrine_mt/model_best.pt"),
        in_dim          = 128,
        hidden_dim      = 128,
        n_layers        = 2,
        n_heads         = 4,
        feat_drop       = 0.0,
        input_drop      = 0.0,   # ignored by v2 HT_HGNN
        tasks           = ["mort_pred", "drug_rec", "los", "readm"],
        drug_vocab_size = 4035,
        drug_vocab_type = "graph_drug_node",   # drug head outputs map to drug_node_ids
    ),
    # v4: full MIMIC-III, 58,976 visits, drug head over 351 4-char NDC prefixes
    "v4": dict(
        version_name    = "v4_mtehr_dbmtl_1000ep",
        train_module    = "train_mt_mimic_v4",
        graph_path      = str(DT / "data/graphs/mimic_clique_graph_mtehr_pretrained.pkl"),
        labels_path     = str(DT / "data/graphs/mimic_labels_mtehr.pkl"),
        entity_path     = str(DT / "data/graphs/mimic_graph_entity_mapping.pkl"),
        model_path      = str(DT / "outputs/v4_mtehr_dbmtl_1000ep/model_best.pt"),
        in_dim          = 128,
        hidden_dim      = 128,
        n_layers        = 2,
        n_heads         = 8,
        feat_drop       = 0.3,
        input_drop      = 0.0,
        tasks           = ["mort_pred", "drug_rec", "los", "readm"],
        # drug_vocab_size resolved at runtime from labels['all_drugs']
        drug_vocab_size = None,
        drug_vocab_type = "ndc_prefix",        # drug head outputs map to NDC 4-char prefixes
    ),
}

# Shared processed-data paths (same MIMIC-III source for both versions)
SHARED = dict(
    drug_nodes_csv  = str(ROOT / "data/processed/drug_nodes.csv"),
    diag_nodes_csv  = str(ROOT / "data/processed/diagnosis_nodes.csv"),
    proc_nodes_csv  = str(ROOT / "data/processed/procedure_nodes.csv"),
    visit_nodes_csv = str(ROOT / "data/processed/visit_nodes.csv"),
    icd_desc_csv    = str(ROOT / "data/raw/mimiciii/D_ICD_DIAGNOSES.csv"),
    out_dir         = str(Path(__file__).parent / "embeddings"),
)


def build_id_maps(entity_mapping, drug_csv, diag_csv, proc_csv, icd_desc_csv,
                  drug_vocab=None, drug_vocab_type="graph_drug_node"):
    """Return reverse maps: node_id (int) -> human-readable string per type.

    drug_vocab_type:
        "graph_drug_node" — v2: drug head outputs map directly to drug_node_ids
                            (use drug_nodes.csv for names)
        "ndc_prefix"      — v4: drug head outputs map to 4-char NDC prefixes
                            (group full NDCs by prefix and pick a representative
                             drug name for each prefix)
    """
    import pandas as pd

    # Visit: node_id -> hadm_id string
    visit_rev = {v: k for k, v in entity_mapping["visit"].items()}

    # Diagnosis: node_id -> ICD-9 code (+ short description if available)
    diag_rev = {v: k for k, v in entity_mapping["diagnosis"].items()}
    icd_desc = {}
    try:
        df_icd = pd.read_csv(icd_desc_csv, dtype=str)
        for _, row in df_icd.iterrows():
            icd_desc[row["ICD9_CODE"].strip()] = row["SHORT_TITLE"].strip()
    except Exception:
        pass
    diag_rev_desc = {
        nid: f"{code} ({icd_desc.get(code, code)})"
        for nid, code in diag_rev.items()
    }

    # Drug name lookup table: drug_node_id -> drug name (from data/processed)
    drug_node_to_name = {}
    try:
        df_drug = pd.read_csv(drug_csv, dtype=str)
        drug_node_to_name = dict(zip(
            df_drug["drug_node_id"].astype(int),
            df_drug["DRUG"],
        ))
    except Exception:
        pass

    # graph drug_node_id -> drug name (for resolving 'prescribed' edges to readable names)
    drug_rev = dict(drug_node_to_name) if drug_node_to_name else {
        v: k for k, v in entity_mapping.get("drug", {}).items()
    }

    # Procedure: node_id -> ICD-9 code
    proc_rev = {}
    try:
        df_proc = pd.read_csv(proc_csv, dtype=str)
        proc_rev = dict(zip(df_proc["procedure_node_id"].astype(int),
                            df_proc["ICD9_CODE"]))
    except Exception:
        proc_rev = {v: k for k, v in entity_mapping.get("procedure", {}).items()}

    # ── Drug-vocab map: drug_head_index -> readable name(s) ────────────────
    drug_head_to_name: dict[int, str] = {}
    if drug_vocab is not None and drug_vocab_type == "ndc_prefix":
        # Group NDC codes by their 4-char prefix; pick the most common /
        # alphabetically-first drug name as representative.
        ndc_to_node = entity_mapping.get("drug", {})
        prefix_to_names: dict[str, list[str]] = defaultdict(list)
        for ndc, nid in ndc_to_node.items():
            prefix = ndc[:4] if len(ndc) >= 4 else ndc
            name = drug_node_to_name.get(nid)
            if name and name not in ("*nf*", "*ind*", "*"):
                prefix_to_names[prefix].append(name)
        for head_idx, prefix in enumerate(drug_vocab):
            names = sorted(set(prefix_to_names.get(str(prefix), [])))
            if names:
                # Show up to 3 representative drug names; the LLM benefits
                # from seeing the cluster rather than a single example.
                repr_name = " / ".join(names[:3])
                if len(names) > 3:
                    repr_name += f" (+{len(names)-3} more)"
            else:
                repr_name = f"NDC-prefix-{prefix}"
            drug_head_to_name[head_idx] = repr_name
    elif drug_vocab is not None and drug_vocab_type == "graph_drug_node":
        # v2: drug_vocab is just the list of drug_node_ids
        for head_idx, drug_node_id in enumerate(drug_vocab):
            drug_head_to_name[head_idx] = drug_rev.get(
                int(drug_node_id), f"drug_{drug_node_id}"
            )

    return {
        "visit":          visit_rev,
        "diagnosis":      diag_rev_desc,
        "drug":           drug_rev,                # node_id -> name (for EHR display)
        "procedure":      proc_rev,
        "drug_head":      drug_head_to_name,       # head_idx -> readable name(s)
        "drug_vocab_type": drug_vocab_type,
    }


def build_visit_metadata(graph, id_maps, labels):
    """Build per-visit metadata dict from graph edges."""
    import dgl

    n_visits = graph.num_nodes("visit")
    visit_rev  = id_maps["visit"]
    diag_rev   = id_maps["diagnosis"]
    drug_rev   = id_maps["drug"]
    proc_rev   = id_maps["procedure"]
    admit_times = graph.nodes["visit"].data["admit_time"].numpy()

    # Build adjacency: visit_node_id -> {diag, drug, proc} sets
    print("  Building visit->diagnosis adjacency…")
    src_d, dst_d = graph.edges(etype="diagnosed")
    v2diag = {}
    for v, d in zip(src_d.tolist(), dst_d.tolist()):
        v2diag.setdefault(v, []).append(diag_rev.get(d, str(d)))

    print("  Building visit->drug adjacency…")
    src_r, dst_r = graph.edges(etype="prescribed")
    v2drug = {}
    for v, d in zip(src_r.tolist(), dst_r.tolist()):
        v2drug.setdefault(v, []).append(drug_rev.get(d, str(d)))

    print("  Building visit->procedure adjacency…")
    src_p, dst_p = graph.edges(etype="treated")
    v2proc = {}
    for v, d in zip(src_p.tolist(), dst_p.tolist()):
        v2proc.setdefault(v, []).append(proc_rev.get(d, str(d)))

    # Build temporal predecessor counts (next_visit edges: prev → next)
    src_t, dst_t = graph.edges(etype="next_visit")
    v2chain_length = {}
    for s, d in zip(src_t.tolist(), dst_t.tolist()):
        v2chain_length[d] = v2chain_length.get(d, 0) + 1

    # Extract GNN-predicted labels for each visit (for metadata)
    mort_labels = labels.get("mort_pred", {})
    readm_labels = labels.get("readm", {})
    los_labels = labels.get("los", {})

    print("  Assembling metadata records…")
    metadata = []
    for node_id in range(n_visits):
        hadm_id = visit_rev.get(node_id, str(node_id))
        metadata.append({
            "node_id":          node_id,
            "hadm_id":          hadm_id,
            "admit_time":       float(admit_times[node_id]),
            "diagnosis_codes":  v2diag.get(node_id, []),
            "medications":      v2drug.get(node_id, []),
            "procedures":       v2proc.get(node_id, []),
            "visit_chain_length": v2chain_length.get(node_id, 0),
            "mort_label":       int(mort_labels.get(node_id, -1)),
            "readm_label":      int(readm_labels.get(node_id, -1)),
            "los_label":        int(los_labels.get(node_id, -1)),
        })
    return metadata


def build_temporal_map(graph) -> dict[int, list[int]]:
    """Build prev_visits: {visit_id: [older_visit_ids]} from next_visit edges."""
    src, dst = graph.edges(etype="next_visit")
    immediate_prev: dict[int, int] = {}
    for s, d in zip(src.tolist(), dst.tolist()):
        immediate_prev[d] = s
    prev_visits: dict[int, list[int]] = {}
    for v in range(graph.num_nodes("visit")):
        chain = []
        cur = v
        while cur in immediate_prev:
            cur = immediate_prev[cur]
            chain.append(cur)
        if chain:
            prev_visits[v] = list(reversed(chain))
    return prev_visits


def get_subgraph(graph, visit_indices_np, device):
    import torch
    vis_set    = torch.from_numpy(visit_indices_np.astype("int64"))
    vis_lookup = set(vis_set.tolist())
    neighbour_sets = {tp: set() for tp in graph.ntypes if tp != "visit"}
    for src_type, rel, dst_type in graph.canonical_etypes:
        src, dst = graph.edges(etype=rel)
        if src_type == "visit" and dst_type != "visit":
            mask = torch.isin(src, vis_set)
            neighbour_sets[dst_type].update(dst[mask].tolist())
        elif dst_type == "visit" and src_type != "visit":
            mask = torch.isin(dst, vis_set)
            neighbour_sets[src_type].update(src[mask].tolist())
    node_dict = {"visit": vis_set}
    for tp, nodes in neighbour_sets.items():
        node_dict[tp] = (
            torch.tensor(sorted(nodes), dtype=torch.long)
            if nodes else torch.zeros(0, dtype=torch.long)
        )
    return graph.subgraph(node_dict).to(device)


def compute_all_scores(graph, model, prev_visits, device, batch_size=2000) -> dict:
    """
    Run all four task heads over all visit nodes in batches.
    Returns dict: {task -> np.ndarray of shape [N_visit, ...]}
    """
    n_visits  = graph.num_nodes("visit")
    all_ids   = np.arange(n_visits)
    tasks     = ["mort_pred", "readm", "los", "drug_rec"]
    scores    = {t: [] for t in tasks}

    for start in range(0, n_visits, batch_size):
        chunk = all_ids[start : start + batch_size]
        sg = get_subgraph(graph, chunk, device)
        with torch.no_grad():
            for task in tasks:
                preds = model(sg, task, chunk.tolist(), prev_visits)
                if task == "drug_rec":
                    preds = torch.sigmoid(preds)
                scores[task].append(preds.cpu().numpy())
        if (start // batch_size + 1) % 5 == 0:
            print(f"    scored {min(start + batch_size, n_visits)}/{n_visits}…")

    return {t: np.concatenate(scores[t], axis=0) for t in tasks}


def import_ht_hgnn(train_module: str):
    """Dynamically import the right HT_HGNN class for a given train script."""
    import importlib
    mod = importlib.import_module(train_module)
    return mod.HT_HGNN, mod.load_pkl


def parse_args():
    ap = argparse.ArgumentParser(
        description="Build FAISS embedding index from an HT-HGNN checkpoint."
    )
    ap.add_argument(
        "--version", choices=list(MODEL_PRESETS.keys()), default="v4",
        help="Model preset to use (default: v4 — newest checkpoint).",
    )
    ap.add_argument(
        "--device", choices=["cpu", "cuda", "auto"], default="cpu",
        help="Inference device (default: cpu — full graph OOMs on GPU).",
    )
    ap.add_argument(
        "--out_dir", type=str, default=SHARED["out_dir"],
        help="Output directory for cache files.",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    preset = dict(MODEL_PRESETS[args.version])
    preset.update({k: v for k, v in SHARED.items() if k != "out_dir"})
    preset["out_dir"] = args.out_dir

    out_dir = Path(preset["out_dir"])
    out_dir.mkdir(exist_ok=True)

    device = (
        "cuda" if (args.device == "cuda" and torch.cuda.is_available())
        else ("cuda" if (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    )
    print(f"[build_embedding_index] version={preset['version_name']}  device={device}")

    # ── Dynamic import of HT_HGNN class for this version ──────────────────
    print(f"Importing HT_HGNN from {preset['train_module']}…")
    HT_HGNN, load_pkl = import_ht_hgnn(preset["train_module"])

    # ── Load graph & labels ────────────────────────────────────────────────
    print(f"Loading graph: {preset['graph_path']}")
    graph = load_pkl(preset["graph_path"])
    graph = graph.to(device)
    n_drug_nodes = graph.num_nodes("drug") if "drug" in graph.ntypes else 0
    print(f"  visits={graph.num_nodes('visit')}, drug_nodes={n_drug_nodes}")

    print(f"Loading labels: {preset['labels_path']}")
    labels = load_pkl(preset["labels_path"])

    # Resolve drug_vocab_size at runtime
    drug_vocab = labels.get("all_drugs")
    if preset.get("drug_vocab_size") is None:
        preset["drug_vocab_size"] = len(drug_vocab) if drug_vocab is not None else n_drug_nodes
    print(f"  drug_vocab_size (head output dim): {preset['drug_vocab_size']}")
    print(f"  drug_vocab_type: {preset['drug_vocab_type']}")

    print(f"Loading entity mapping: {preset['entity_path']}")
    entity_mapping = load_pkl(preset["entity_path"])

    # ── Build human-readable ID maps ───────────────────────────────────────
    print("Building ID maps…")
    try:
        import pandas as pd  # noqa: F401
        id_maps = build_id_maps(
            entity_mapping,
            preset["drug_nodes_csv"],
            preset["diag_nodes_csv"],
            preset["proc_nodes_csv"],
            preset["icd_desc_csv"],
            drug_vocab=drug_vocab,
            drug_vocab_type=preset["drug_vocab_type"],
        )
        with open(out_dir / "id_maps.pkl", "wb") as f:
            pickle.dump(id_maps, f)
        print(f"  Saved id_maps.pkl  (drug_head map size: {len(id_maps['drug_head'])})")
    except ImportError:
        print("  pandas not available — skipping id_maps.pkl")
        id_maps = {
            "visit":     {v: k for k, v in entity_mapping["visit"].items()},
            "diagnosis": {v: k for k, v in entity_mapping["diagnosis"].items()},
            "drug":      {v: k for k, v in entity_mapping.get("drug", {}).items()},
            "procedure": {v: k for k, v in entity_mapping.get("procedure", {}).items()},
            "drug_head": {},
            "drug_vocab_type": preset["drug_vocab_type"],
        }

    # ── Instantiate model ──────────────────────────────────────────────────
    print("Building model…")
    # v4's HT_HGNN signature has an extra `input_drop` kwarg; pass it if supported.
    import inspect
    sig = inspect.signature(HT_HGNN.__init__)
    extra_kwargs = {}
    if "input_drop" in sig.parameters:
        extra_kwargs["input_drop"] = preset["input_drop"]

    model = HT_HGNN(
        G               = graph,
        in_dim          = preset["in_dim"],
        hidden_dim      = preset["hidden_dim"],
        drug_vocab_size = preset["drug_vocab_size"],
        n_layers        = preset["n_layers"],
        n_heads         = preset["n_heads"],
        tasks           = preset["tasks"],
        dropout         = preset["feat_drop"],
        **extra_kwargs,
    ).to(device)

    print(f"Loading weights from {preset['model_path']}…")
    state = torch.load(preset["model_path"], map_location=device)
    model.load_state_dict(state)
    model.eval()
    print("  Model loaded and set to eval()")

    # ── Extract embeddings ─────────────────────────────────────────────────
    print("Running get_embeddings on full graph…")
    with torch.no_grad():
        emb_dict = model.get_embeddings(graph)

    visit_embs = emb_dict["visit"].cpu().numpy()
    drug_embs  = emb_dict["drug"].cpu().numpy() if "drug" in emb_dict else None
    print(f"  Visit embeddings: {visit_embs.shape}")
    if drug_embs is not None:
        print(f"  Drug  embeddings: {drug_embs.shape}")

    # ── Build FAISS index (cosine similarity via L2-norm + inner product) ──
    print("Building FAISS index…")
    visit_norm = visit_embs / (np.linalg.norm(visit_embs, axis=1, keepdims=True) + 1e-9)
    index = faiss.IndexFlatIP(visit_norm.shape[1])
    index.add(visit_norm.astype(np.float32))
    faiss.write_index(index, str(out_dir / "visit_index.faiss"))
    print(f"  Saved visit_index.faiss ({index.ntotal} vectors)")

    # ── Build visit metadata ───────────────────────────────────────────────
    print("Building visit metadata…")
    graph_cpu = graph.to("cpu")
    metadata = build_visit_metadata(graph_cpu, id_maps, labels)

    with open(out_dir / "visit_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)
    print(f"  Saved visit_metadata.pkl ({len(metadata)} records)")

    # ── Save raw visit embeddings for later retrieval ──────────────────────
    np.save(str(out_dir / "visit_embeddings.npy"), visit_norm.astype(np.float32))

    # ── Save drug embeddings ───────────────────────────────────────────────
    if drug_embs is not None:
        with open(out_dir / "drug_embeddings.pkl", "wb") as f:
            pickle.dump({"embeddings": drug_embs}, f)
        print("  Saved drug_embeddings.pkl")

    # ── Compute and cache all task scores ──────────────────────────────────
    print("Computing task scores for all visits (batched)…")
    prev_visits = build_temporal_map(graph.to("cpu"))
    graph_device = graph.to(device)
    task_scores = compute_all_scores(graph_device, model, prev_visits, device)
    with open(out_dir / "visit_scores.pkl", "wb") as f:
        pickle.dump(task_scores, f)
    print("  Saved visit_scores.pkl")
    with open(out_dir / "prev_visits.pkl", "wb") as f:
        pickle.dump(prev_visits, f)
    print("  Saved prev_visits.pkl")

    # ── Persist a small model_info.json so downstream tools know which
    #    checkpoint produced the cache (drug vocab type matters!) ───────────
    model_info = {
        "version":          args.version,
        "version_name":     preset["version_name"],
        "checkpoint":       preset["model_path"],
        "graph_path":       preset["graph_path"],
        "labels_path":      preset["labels_path"],
        "entity_path":      preset["entity_path"],
        "drug_vocab_type":  preset["drug_vocab_type"],
        "drug_vocab_size":  preset["drug_vocab_size"],
        "n_visits":         int(graph.num_nodes("visit")),
        "n_heads":          preset["n_heads"],
        "feat_drop":        preset["feat_drop"],
    }
    with open(out_dir / "model_info.json", "w") as f:
        json.dump(model_info, f, indent=2)
    print("  Saved model_info.json")

    print("\n[build_embedding_index] Done. Files in embeddings/:")
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            print(f"  {p.name}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
