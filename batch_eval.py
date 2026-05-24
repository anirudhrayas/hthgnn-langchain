#!/usr/bin/env python
"""
Batch evaluation — runs the workflow on a subsample of test visits and
produces a results table comparing HT-HGNN-only vs HT-HGNN+LangChain.

Usage:
    conda run -n htgnn_py312 python batch_eval.py --n_visits 50 --split test
    conda run -n htgnn_py312 python batch_eval.py --n_visits 200

Output:
    outputs/batch_eval/results.json   — per-visit predictions + latencies
    outputs/batch_eval/summary.json   — aggregated metrics table
"""

import argparse
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n_visits",  type=int,  default=50,
                   help="Number of test visits to evaluate (default: 50)")
    p.add_argument("--split",     type=str,  default="test",
                   choices=["test", "train", "all"],
                   help="Which data split to sample from")
    p.add_argument("--model",     type=str,  default="claude-haiku-4-5-20251001",
                   help="LLM model (haiku recommended to reduce cost in batch mode)")
    p.add_argument("--seed",      type=int,  default=42)
    p.add_argument("--output_dir", type=str,
                   default=str(Path(__file__).parent / "outputs" / "batch_eval"))
    p.add_argument("--gnn_only", action="store_true",
                   help="Run HT-HGNN inference only (no LLM calls) for metrics comparison")
    return p.parse_args()


def load_test_visit_ids(split: str, seed: int, n: int) -> list[int]:
    """Sample visit node IDs from the specified split."""
    meta_path = Path(__file__).parent / "embeddings" / "visit_metadata.pkl"
    if not meta_path.exists():
        raise FileNotFoundError("Run build_embedding_index.py first.")

    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    # Use the training script's seed=612 / train_frac=0.9 to reproduce the split
    all_ids = [m["node_id"] for m in metadata]
    rng = random.Random(612)   # must match train_mt_v2 CFG seed
    shuffled = all_ids[:]
    rng.shuffle(shuffled)
    n_train = int(len(shuffled) * 0.9)
    train_ids = set(shuffled[:n_train])
    test_ids  = set(shuffled[n_train:])

    if split == "test":
        pool = list(test_ids)
    elif split == "train":
        pool = list(train_ids)
    else:
        pool = all_ids

    rng2 = random.Random(seed)
    rng2.shuffle(pool)
    return pool[:n]


def gnn_only_eval(visit_ids: list[int]) -> list[dict]:
    """Extract HT-HGNN scores without any LLM calls."""
    from tools.gnn_tool import _get_service, LOS_BUCKETS

    svc = _get_service()
    results = []
    for i, nid in enumerate(visit_ids):
        t0 = time.time()
        raw = svc.get_scores(nid)
        elapsed = time.time() - t0
        results.append({
            "visit_node_id": nid,
            "mort_prob":     raw.get("mort_pred", 0.0),
            "readm_prob":    raw.get("readm", 0.0),
            "los_bucket":    raw.get("los", 0),
            "top_drug_ids":  raw.get("drug_rec", {}).get("top_drug_ids", []),
            "elapsed_gnn_s": elapsed,
        })
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(visit_ids)}] HT-HGNN-only…")
    return results


def full_pipeline_eval(visit_ids: list[int], model: str) -> list[dict]:
    """Run full HT-HGNN + LangChain workflow."""
    from graph.workflow import run_workflow

    results = []
    for i, nid in enumerate(visit_ids):
        t0 = time.time()
        try:
            state = run_workflow(visit_node_id=nid, model_name=model)
            elapsed = time.time() - t0
            gnn     = state.get("gnn_scores", {})
            drug    = state.get("drug_rec_output")
            critique = state.get("critique_output")
            results.append({
                "visit_node_id":          nid,
                "mort_prob":              gnn.get("mort_prob", 0.0),
                "readm_prob":             gnn.get("readm_prob", 0.0),
                "los_bucket":             gnn.get("los_bucket", 0),
                "n_drug_recommendations": len(getattr(drug, "recommended", [])),
                "n_interactions_removed": len(getattr(drug, "removed_for_interaction", [])),
                "critique_severity":      getattr(critique, "severity", "none"),
                "critique_confidence":    getattr(critique, "overall_confidence", "—"),
                "errors":                 state.get("errors", []),
                "elapsed_total_s":        elapsed,
            })
        except Exception as e:
            results.append({
                "visit_node_id": nid,
                "error": str(e),
                "elapsed_total_s": time.time() - t0,
            })
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{len(visit_ids)}] Full pipeline…")
    return results


def compute_summary(
    gnn_results: list[dict],
    pipeline_results: list[dict] | None,
    metadata: list[dict],
) -> dict:
    """Compute aggregated metrics."""
    import numpy as np

    meta_map = {m["node_id"]: m for m in metadata}

    def roc_auc(probs, labels):
        from sklearn.metrics import roc_auc_score  # type: ignore
        try:
            return float(roc_auc_score(labels, probs))
        except Exception:
            return None

    def binary_metrics(results, prob_key, label_key):
        probs, labels = [], []
        for r in results:
            nid = r["visit_node_id"]
            m   = meta_map.get(nid, {})
            lab = m.get(label_key, -1)
            if lab == -1:
                continue
            probs.append(r.get(prob_key, 0.0))
            labels.append(lab)
        if not probs:
            return {}
        auc = roc_auc(probs, labels)
        preds = [1 if p >= 0.5 else 0 for p in probs]
        acc   = sum(p == l for p, l in zip(preds, labels)) / len(labels)
        return {"auc": auc, "accuracy": acc, "n": len(labels)}

    summary: dict = {
        "n_visits": len(gnn_results),
        "gnn_only": {
            "mortality":    binary_metrics(gnn_results, "mort_prob",  "mort_label"),
            "readmission":  binary_metrics(gnn_results, "readm_prob", "readm_label"),
            "avg_latency_ms": int(
                1000 * sum(r.get("elapsed_gnn_s", 0) for r in gnn_results) / max(1, len(gnn_results))
            ),
        }
    }

    if pipeline_results:
        valid = [r for r in pipeline_results if "error" not in r]
        n_interactions_removed = sum(r.get("n_interactions_removed", 0) for r in valid)
        n_total_recommendations = sum(r.get("n_drug_recommendations", 0) for r in valid)
        latencies = [r["elapsed_total_s"] for r in valid]
        summary["gnn_plus_langchain"] = {
            "n_successful":         len(valid),
            "n_errors":             len(pipeline_results) - len(valid),
            "avg_latency_s":        round(sum(latencies) / max(1, len(latencies)), 2),
            "p50_latency_s":        round(sorted(latencies)[len(latencies)//2], 2) if latencies else 0,
            "p95_latency_s":        round(sorted(latencies)[int(len(latencies)*0.95)], 2) if latencies else 0,
            "drug_interactions_caught_pct": (
                f"{n_interactions_removed}/{n_total_recommendations + n_interactions_removed} "
                f"({n_interactions_removed / max(1, n_total_recommendations + n_interactions_removed):.1%})"
            ),
            "critique_major_pct": (
                sum(1 for r in valid if r.get("critique_severity") == "major") / max(1, len(valid))
            ),
        }

    return summary


def main():
    args = parse_args()

    if not os.getenv("ANTHROPIC_API_KEY") and not args.gnn_only:
        print("[ERROR] Set ANTHROPIC_API_KEY or use --gnn_only.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[batch_eval] Loading test visits (split={args.split}, n={args.n_visits})…")
    visit_ids = load_test_visit_ids(args.split, args.seed, args.n_visits)
    print(f"  Selected {len(visit_ids)} visits.")

    print("\n[batch_eval] Running HT-HGNN-only evaluation…")
    gnn_results = gnn_only_eval(visit_ids)

    pipeline_results = None
    if not args.gnn_only:
        print(f"\n[batch_eval] Running full pipeline (model={args.model})…")
        pipeline_results = full_pipeline_eval(visit_ids, args.model)

    # Load metadata for label lookup
    with open(Path(__file__).parent / "embeddings" / "visit_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)

    print("\n[batch_eval] Computing summary…")
    summary = compute_summary(gnn_results, pipeline_results, metadata)

    # Save results
    with open(out_dir / "gnn_results.json", "w") as f:
        json.dump(gnn_results, f, indent=2, default=str)

    if pipeline_results:
        with open(out_dir / "pipeline_results.json", "w") as f:
            json.dump(pipeline_results, f, indent=2, default=str)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("BATCH EVALUATION SUMMARY")
    print("="*60)
    print(json.dumps(summary, indent=2))
    print(f"\n[✓] Results saved to {out_dir}/")


if __name__ == "__main__":
    main()
