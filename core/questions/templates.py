"""Step 1 question set: five global measurements per ECG (tiers T2-T4)."""

TEMPLATES = {
    "hr_bpm": ("T2", "What is the ventricular heart rate in beats per minute?", "bpm"),
    "pr_ms": ("T3", "Measure the PR interval: from the earliest P-wave onset in any lead to the earliest QRS onset in any lead.", "ms"),
    "qrs_ms": ("T3", "Measure the QRS duration: from the earliest QRS onset in any lead to the latest QRS offset in any lead.", "ms"),
    "qt_ms": ("T3", "Measure the QT interval: from the earliest QRS onset in any lead to the latest T-wave end in any lead.", "ms"),
    "qtc_f_ms": ("T4", "Compute the QTc using Fridericia's formula (QTc = QT / RR^(1/3), with QT and RR in seconds). Give QTc in ms.", "ms"),
}


def make_questions(ecg_id: str, reference: dict, adjudication: dict) -> list[dict]:
    qs = []
    for key, (tier, text, unit) in TEMPLATES.items():
        if adjudication[key]["status"] != "agree":
            continue
        qs.append({
            "qid": f"{ecg_id}-{key}",
            "ecg_id": ecg_id,
            "tier": tier,
            "param": key,
            "scope": "global",
            "text": text,
            "unit": unit,
            "answer": round(reference[key], 1),
        })
    return qs
