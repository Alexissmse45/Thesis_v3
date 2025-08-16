import re
from collections import defaultdict

# Simple Rule-Based System (RBS) for contextual text input.
# Returns: dict with keys: label, confidence, severity, advice_text

RULES = [
    {
        "label": "bleeding",
        "keywords": ["bleed", "bleeding", "blood", "cut", "laceration", "gash"],
        "severity": "moderate",
        "advice": "Apply direct pressure with a clean cloth for 10 minutes. Elevate if possible. If bleeding does not stop or is severe, seek emergency care."
    },
    {
        "label": "burn",
        "keywords": ["burn", "scald", "blister", "heat", "hot", "fire"],
        "severity": "moderate",
        "advice": "Cool the burn under running water for 20 minutes. Do not apply ice or butter. Cover loosely with a sterile, non-adhesive bandage."
    },
    {
        "label": "fracture",
        "keywords": ["fracture", "broken", "crack", "bone", "deformity", "immobilize"],
        "severity": "high",
        "advice": "Immobilize the area, do not straighten the limb. Apply cold pack wrapped in cloth. Seek urgent medical care."
    },
    {
        "label": "allergic reaction",
        "keywords": ["allergy", "rash", "hives", "swelling", "itchy", "anaphylaxis", "wheeze"],
        "severity": "high",
        "advice": "If breathing difficulty or swelling of tongue/lips: call emergency services immediately. If available, use epinephrine auto-injector."
    },
    {
        "label": "choking",
        "keywords": ["choke", "choking", "can't breathe", "cannot breathe", "airway", "coughing fit"],
        "severity": "high",
        "advice": "Ask 'Are you choking?'. If unable to cough or speak, perform 5 back blows and 5 abdominal thrusts (Heimlich). Call emergency services."
    },
]

SEEK_PROFESSIONAL = "Confidence is low. Please seek professional medical help or provide more details."

def rbs_infer(text: str):
    if not text or not text.strip():
        return None

    text_lower = text.lower()
    scores = []
    for rule in RULES:
        hits = sum(1 for kw in rule["keywords"] if kw in text_lower)
        if hits:
            # simple confidence heuristic: keyword coverage normalized
            conf = min(0.95, 0.4 + 0.15 * hits)
            scores.append((conf, rule))

    if not scores:
        return {
            "label": "unknown",
            "confidence": 0.3,
            "severity": "moderate",
            "advice_text": SEEK_PROFESSIONAL,
            "is_low": True,
        }

    # pick best rule
    conf, rule = max(scores, key=lambda x: x[0])
    return {
        "label": rule["label"],
        "confidence": conf,
        "severity": rule["severity"],
        "advice_text": rule["advice"],
        "is_low": conf < 0.6,
    }
