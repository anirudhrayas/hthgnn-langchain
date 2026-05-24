"""
LangChain tool: get_drug_class

Maps drug names to ATC (Anatomical Therapeutic Chemical) top-level classes.
Used to check recommendation diversity so the top-K drugs aren't all
from one pharmacological class.
"""

from __future__ import annotations
from langchain_core.tools import tool

# Simplified ATC level-1 classification rules (pattern -> class label)
# Ordered from most-specific to least-specific; first match wins.
_ATC_RULES: list[tuple[str, str]] = [
    # A — Alimentary tract and metabolism
    ("insulin",          "A10 — Insulin"),
    ("metformin",        "A10 — Biguanides"),
    ("glipizide",        "A10 — Sulfonylureas"),
    ("omeprazole",       "A02 — Proton pump inhibitor"),
    ("pantoprazole",     "A02 — Proton pump inhibitor"),
    ("ranitidine",       "A02 — H2 antagonist"),
    ("ondansetron",      "A04 — Antiemetic (5-HT3)"),
    ("metoclopramide",   "A03 — GI prokinetic"),
    ("lactulose",        "A06 — Laxative"),
    ("docusate",         "A06 — Stool softener"),

    # B — Blood and blood-forming organs
    ("heparin",          "B01 — Anticoagulant (unfractionated heparin)"),
    ("warfarin",         "B01 — Anticoagulant (vitamin K antagonist)"),
    ("enoxaparin",       "B01 — Anticoagulant (LMWH)"),
    ("aspirin",          "B01 — Antiplatelet"),
    ("clopidogrel",      "B01 — Antiplatelet (P2Y12)"),
    ("iron",             "B03 — Iron supplement"),
    ("erythropoietin",   "B03 — Erythropoiesis stimulant"),

    # C — Cardiovascular system
    ("amiodarone",       "C01 — Antiarrhythmic (class III)"),
    ("digoxin",          "C01 — Cardiac glycoside"),
    ("metoprolol",       "C07 — Beta-blocker"),
    ("atenolol",         "C07 — Beta-blocker"),
    ("carvedilol",       "C07 — Alpha/beta-blocker"),
    ("lisinopril",       "C09 — ACE inhibitor"),
    ("enalapril",        "C09 — ACE inhibitor"),
    ("losartan",         "C09 — ARB"),
    ("valsartan",        "C09 — ARB"),
    ("amlodipine",       "C08 — Calcium channel blocker"),
    ("diltiazem",        "C08 — Calcium channel blocker"),
    ("furosemide",       "C03 — Loop diuretic"),
    ("spironolactone",   "C03 — Potassium-sparing diuretic"),
    ("hydrochlorothiazide", "C03 — Thiazide diuretic"),
    ("nitrate",          "C01 — Nitrate"),
    ("nitroglycerin",    "C01 — Nitrate"),
    ("atorvastatin",     "C10 — Statin"),
    ("simvastatin",      "C10 — Statin"),
    ("rosuvastatin",     "C10 — Statin"),

    # D — Dermatologicals
    ("tacrolimus",       "D11 — Immunosuppressant (topical/systemic)"),

    # G — Genitourinary system and sex hormones
    ("tamsulosin",       "G04 — Alpha-blocker (BPH)"),

    # H — Systemic hormonal preparations
    ("hydrocortisone",   "H02 — Corticosteroid"),
    ("prednisone",       "H02 — Corticosteroid"),
    ("dexamethasone",    "H02 — Corticosteroid"),
    ("levothyroxine",    "H03 — Thyroid hormone"),

    # J — Anti-infectives
    ("vancomycin",       "J01 — Glycopeptide antibiotic"),
    ("piperacillin",     "J01 — Beta-lactam antibiotic (penicillin)"),
    ("meropenem",        "J01 — Carbapenem antibiotic"),
    ("imipenem",         "J01 — Carbapenem antibiotic"),
    ("cefazolin",        "J01 — Cephalosporin antibiotic (1st gen)"),
    ("ceftriaxone",      "J01 — Cephalosporin antibiotic (3rd gen)"),
    ("ciprofloxacin",    "J01 — Fluoroquinolone antibiotic"),
    ("levofloxacin",     "J01 — Fluoroquinolone antibiotic"),
    ("metronidazole",    "J01 — Nitroimidazole antibiotic"),
    ("fluconazole",      "J02 — Antifungal (azole)"),
    ("acyclovir",        "J05 — Antiviral"),
    ("gentamicin",       "J01 — Aminoglycoside antibiotic"),
    ("tobramycin",       "J01 — Aminoglycoside antibiotic"),

    # M — Musculo-skeletal system
    ("ibuprofen",        "M01 — NSAID"),
    ("naproxen",         "M01 — NSAID"),
    ("ketorolac",        "M01 — NSAID (parenteral)"),
    ("allopurinol",      "M04 — Antigout"),
    ("colchicine",       "M04 — Antigout"),

    # N — Nervous system
    ("morphine",         "N02 — Opioid analgesic"),
    ("fentanyl",         "N01 — Opioid (anaesthetic/analgesic)"),
    ("oxycodone",        "N02 — Opioid analgesic"),
    ("tramadol",         "N02 — Opioid analgesic"),
    ("hydromorphone",    "N02 — Opioid analgesic"),
    ("acetaminophen",    "N02 — Non-opioid analgesic"),
    ("midazolam",        "N05 — Benzodiazepine"),
    ("lorazepam",        "N05 — Benzodiazepine"),
    ("diazepam",         "N05 — Benzodiazepine"),
    ("haloperidol",      "N05 — Antipsychotic (typical)"),
    ("quetiapine",       "N05 — Antipsychotic (atypical)"),
    ("sertraline",       "N06 — SSRI antidepressant"),
    ("fluoxetine",       "N06 — SSRI antidepressant"),
    ("escitalopram",     "N06 — SSRI antidepressant"),
    ("gabapentin",       "N03 — Anticonvulsant"),
    ("phenytoin",        "N03 — Anticonvulsant"),
    ("levetiracetam",    "N03 — Anticonvulsant"),
    ("propofol",         "N01 — IV anaesthetic"),

    # R — Respiratory system
    ("albuterol",        "R03 — Bronchodilator (SABA)"),
    ("ipratropium",      "R03 — Anticholinergic bronchodilator"),
    ("fluticasone",      "R03 — Inhaled corticosteroid"),

    # V — Various
    ("potassium chloride", "V06 — Electrolyte supplement"),
    ("sodium chloride",    "V06 — Electrolyte/IV fluid"),
    ("albumin",            "B05 — Plasma expander"),
]


def _classify(drug_name: str) -> str:
    lower = drug_name.lower()
    for pattern, cls in _ATC_RULES:
        if pattern in lower:
            return cls
    return "Unknown"


@tool
def get_drug_classes(drug_names: list[str]) -> dict:
    """
    Map a list of drug names to their ATC pharmacological classes.

    Args:
        drug_names: list of drug name strings

    Returns dict with:
        classifications — dict mapping drug_name -> ATC class string
        class_counts    — dict mapping class -> number of drugs in class
        diversity_score — fraction of unique classes (higher = more diverse)
    """
    classifications = {d: _classify(d) for d in drug_names}
    classes_present = list(classifications.values())
    class_counts: dict[str, int] = {}
    for c in classes_present:
        class_counts[c] = class_counts.get(c, 0) + 1

    n_unique = len(set(c for c in classes_present if c != "Unknown"))
    diversity = n_unique / max(1, len(drug_names))

    return {
        "classifications": classifications,
        "class_counts":    class_counts,
        "diversity_score": round(diversity, 3),
    }
