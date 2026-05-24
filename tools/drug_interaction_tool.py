"""
LangChain tool: check_drug_interactions

Checks for known drug-drug interactions using a curated static table
derived from common clinical interaction pairs.  For production this
would call RxNorm / DrugBank APIs, but for the interview demo we use
a local static table covering the most clinically significant pairs
found in MIMIC-III.
"""

from __future__ import annotations
from langchain_core.tools import tool

# ── Static interaction table ──────────────────────────────────────────────────
# Format: frozenset({drug_a_pattern, drug_b_pattern}) -> interaction description
# All patterns are lowercase substrings; a drug matches if pattern in drug_name.lower()

_INTERACTIONS: list[tuple[tuple[str, str], str]] = [
    # Anticoagulants
    (("warfarin", "aspirin"),
     "MAJOR: Warfarin + Aspirin — increased bleeding risk (antiplatelet + anticoagulant)."),
    (("warfarin", "ibuprofen"),
     "MAJOR: Warfarin + NSAIDs — increased bleeding risk."),
    (("warfarin", "heparin"),
     "MAJOR: Warfarin + Heparin — additive anticoagulant effect; monitor INR closely."),
    (("warfarin", "fluconazole"),
     "MAJOR: Warfarin + Fluconazole — CYP2C9 inhibition raises warfarin levels."),
    (("warfarin", "amiodarone"),
     "MAJOR: Warfarin + Amiodarone — CYP2C9 inhibition, significant INR elevation."),

    # QT prolongation
    (("amiodarone", "haloperidol"),
     "MAJOR: Amiodarone + Haloperidol — additive QT prolongation, risk of torsades."),
    (("ciprofloxacin", "amiodarone"),
     "MAJOR: Ciprofloxacin + Amiodarone — QT prolongation risk."),
    (("metronidazole", "amiodarone"),
     "MODERATE: Metronidazole + Amiodarone — potential QT prolongation."),
    (("ondansetron", "amiodarone"),
     "MODERATE: Ondansetron + Amiodarone — additive QT prolongation."),

    # Serotonin syndrome
    (("tramadol", "ssri"),
     "MAJOR: Tramadol + SSRI — serotonin syndrome risk."),
    (("linezolid", "ssri"),
     "MAJOR: Linezolid + SSRI — serotonin syndrome (MAO inhibitor effect)."),
    (("fentanyl", "ssri"),
     "MODERATE: Fentanyl + SSRI — serotonin syndrome risk."),

    # Nephrotoxicity
    (("vancomycin", "gentamicin"),
     "MAJOR: Vancomycin + Aminoglycosides — additive nephrotoxicity and ototoxicity."),
    (("vancomycin", "tobramycin"),
     "MAJOR: Vancomycin + Tobramycin — additive nephrotoxicity."),
    (("nsaid", "ace inhibitor"),
     "MODERATE: NSAIDs + ACE inhibitors — reduced antihypertensive effect, renal impairment."),
    (("ibuprofen", "lisinopril"),
     "MODERATE: NSAIDs + ACE inhibitors — acute renal failure risk in vulnerable patients."),

    # Glucose / insulin
    (("insulin", "metformin"),
     "MINOR: Insulin + Metformin — additive hypoglycemic effect; monitor glucose."),
    (("metformin", "contrast"),
     "MAJOR: Metformin + IV Contrast — risk of contrast-induced nephropathy → lactic acidosis."),

    # CNS depression
    (("morphine", "benzodiazepine"),
     "MAJOR: Opioids + Benzodiazepines — additive CNS/respiratory depression."),
    (("fentanyl", "benzodiazepine"),
     "MAJOR: Fentanyl + Benzodiazepines — additive CNS/respiratory depression."),
    (("oxycodone", "benzodiazepine"),
     "MAJOR: Oxycodone + Benzodiazepines — additive CNS/respiratory depression."),

    # Antibiotics
    (("ciprofloxacin", "warfarin"),
     "MAJOR: Fluoroquinolones + Warfarin — CYP1A2 inhibition, increased INR."),
    (("metronidazole", "warfarin"),
     "MAJOR: Metronidazole + Warfarin — CYP2C9 inhibition, elevated INR."),

    # Electrolytes / cardiac
    (("digoxin", "furosemide"),
     "MODERATE: Digoxin + Loop Diuretics — hypokalemia potentiates digoxin toxicity."),
    (("digoxin", "amiodarone"),
     "MAJOR: Digoxin + Amiodarone — increased digoxin levels, toxicity risk."),
    (("lithium", "furosemide"),
     "MAJOR: Lithium + Furosemide — reduced lithium excretion, toxicity risk."),

    # ACE/ARB + potassium
    (("lisinopril", "spironolactone"),
     "MODERATE: ACE inhibitor + Spironolactone — hyperkalemia risk."),
    (("losartan", "spironolactone"),
     "MODERATE: ARB + Spironolactone — hyperkalemia risk."),
]


def _check_pair(drug_a: str, drug_b: str) -> list[str]:
    a, b = drug_a.lower(), drug_b.lower()
    warnings = []
    for (pat1, pat2), msg in _INTERACTIONS:
        if (pat1 in a or pat1 in b) and (pat2 in a or pat2 in b):
            warnings.append(msg)
    return warnings


@tool
def check_drug_interactions(drug_names: list[str]) -> dict:
    """
    Check for clinically significant drug-drug interactions in a medication list.

    Args:
        drug_names: list of drug name strings (as returned by HT-HGNN drug recommendation)

    Returns dict with:
        interactions — list of interaction warning strings
        n_checked    — number of drug pairs evaluated
        safe_drugs   — drugs with no detected interactions
        flagged_drugs — drugs involved in at least one interaction
    """
    interactions = []
    flagged = set()

    n = len(drug_names)
    n_checked = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            warns = _check_pair(drug_names[i], drug_names[j])
            for w in warns:
                interactions.append(w)
                flagged.add(drug_names[i])
                flagged.add(drug_names[j])

    safe = [d for d in drug_names if d not in flagged]
    return {
        "interactions":  interactions,
        "n_checked":     n_checked,
        "safe_drugs":    safe,
        "flagged_drugs": list(flagged),
    }
