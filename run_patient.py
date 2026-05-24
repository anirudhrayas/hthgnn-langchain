#!/usr/bin/env python
"""
CLI entry point — run the full clinical LangGraph workflow for a single patient.

Usage:
    conda run -n htgnn_py312 python run_patient.py --visit_node_id 1234
    conda run -n htgnn_py312 python run_patient.py --visit_node_id 1234 --model claude-haiku-4-5-20251001

Output:
    Prints the final clinical report to stdout
    Saves structured JSON to outputs/langchain_reports/{visit_node_id}.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    p = argparse.ArgumentParser(
        description="Run HT-HGNN + LangChain clinical workflow for a single patient visit."
    )
    p.add_argument(
        "--visit_node_id", type=int, required=True,
        help="Graph node ID for the visit (0-indexed, NOT the MIMIC hadm_id). "
             "Range: 0 – 35605.",
    )
    p.add_argument(
        "--model", type=str, default="claude-sonnet-4-6",
        help="Anthropic model ID (default: claude-sonnet-4-6).",
    )
    p.add_argument(
        "--output_dir", type=str,
        default=str(Path(__file__).parent / "outputs" / "langchain_reports"),
        help="Directory to save JSON report.",
    )
    p.add_argument(
        "--no_save", action="store_true",
        help="Print report only; do not write JSON.",
    )
    return p.parse_args()


def state_to_json(state: dict) -> dict:
    """Serialize workflow state to a JSON-safe dict."""
    def _serialize(obj):
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if hasattr(obj, "__dict__"):
            return {k: _serialize(v) for k, v in obj.__dict__.items()}
        if isinstance(obj, list):
            return [_serialize(i) for i in obj]
        if isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        return obj

    return {
        "visit_node_id":       state.get("visit_node_id"),
        "hadm_id":             state.get("context_dict", {}).get("hadm_id"),
        "model":               state.get("model_name"),
        "gnn_scores":          state.get("gnn_scores"),
        "cohort_summary":      state.get("cohort_summary"),
        "mortality_output":    _serialize(state.get("mortality_output")),
        "readmission_output":  _serialize(state.get("readmission_output")),
        "los_output":          _serialize(state.get("los_output")),
        "drug_rec_output":     _serialize(state.get("drug_rec_output")),
        "critique_output":     _serialize(state.get("critique_output")),
        "final_report":        state.get("final_report"),
        "errors":              state.get("errors", []),
    }


def main():
    args = parse_args()

    print(f"\n{'='*70}")
    print(f"  Heterogeneous Temporal Hyper-GNN (HT-HGNN) + LangChain Workflow")
    print(f"  Visit node ID : {args.visit_node_id}")
    print(f"  LLM model     : {args.model}")
    print(f"{'='*70}\n")

    # Validate ANTHROPIC_API_KEY
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("[ERROR] ANTHROPIC_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    from graph.workflow import run_workflow

    t0 = time.time()
    print("[1/6] Running embed node (HT-HGNN inference)…", flush=True)

    state = run_workflow(
        visit_node_id = args.visit_node_id,
        model_name    = args.model,
    )

    elapsed = time.time() - t0
    print(f"\n[✓] Workflow complete in {elapsed:.1f}s\n")

    # Print errors if any
    errors = state.get("errors", [])
    if errors:
        print(f"[WARNINGS] {len(errors)} non-fatal error(s):")
        for e in errors:
            print(f"  - {e}")
        print()

    # Print critique
    critique = state.get("critique_output")
    if critique:
        severity = getattr(critique, "severity", "none")
        confidence = getattr(critique, "overall_confidence", "—")
        issues = getattr(critique, "issues", [])
        print(f"[QA Critique] Severity={severity}, Confidence={confidence}")
        if issues:
            print("  Issues flagged:")
            for issue in issues:
                print(f"    - {issue}")
        print()

    # Print report
    report = state.get("final_report", "Report not generated.")
    print(report)

    # Save JSON
    if not args.no_save:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{args.visit_node_id}.json"
        data = state_to_json(state)
        data["elapsed_seconds"] = elapsed
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"\n[✓] Report saved to {out_path}")


if __name__ == "__main__":
    main()
