"""Step 1 question set: five global measurements per ECG (tiers T2-T4)."""

TEMPLATES = {
    "hr_bpm": ("T2", "What is the ventricular heart rate in beats per minute? Compute it as 60 divided by the "
                     "mean RR interval (seconds) between consecutive QRS complexes on the rhythm strip.", "bpm"),
    "pr_ms": ("T3", "Measure the PR interval: from the earliest P-wave onset in any lead to the earliest QRS onset in any lead.", "ms"),
    "qrs_ms": ("T3", "Measure the QRS duration: from the earliest QRS onset in any lead to the latest QRS offset in any lead.", "ms"),
    "qt_ms": ("T3", "Measure the QT interval: from the earliest QRS onset in any lead to the latest T-wave end in any lead.", "ms"),
    "qtc_f_ms": ("T4", "Compute the QTc using Fridericia's formula (QTc = QT / RR^(1/3), with QT and RR in seconds). Give QTc in ms.", "ms"),
}


def make_questions(image_id: str, ecg_id: str, reference: dict, adjudication: dict,
                   variant: str = "base", twin_image_id: str | None = None,
                   verified_by: dict | None = None) -> list[dict]:
    """One question per verified parameter of one image.

    Verified = adjudicated agree on this image, or, for signal-noise and photo variants,
    on the clean twin (`verified_by` = the twin's adjudication); the reference is the same
    generator truth either way. `verified_on` says which ("image" whenever this image
    agrees); `pixel_status` keeps this image's own adjudication.
    """
    gate = adjudication if verified_by is None else verified_by
    qs = []
    for key, (tier, text, unit) in TEMPLATES.items():
        if gate[key]["status"] != "agree":
            continue
        qs.append({
            "qid": f"{image_id}-{key}",
            "image_id": image_id,
            "ecg_id": ecg_id,
            "variant": variant,
            "twin_image_id": twin_image_id,
            "tier": tier,
            "param": key,
            "scope": "global",
            "text": text,
            "unit": unit,
            "answer": round(reference[key], 1),
            "verified_on": "image" if adjudication[key]["status"] == "agree" else "clean_twin",
            "pixel_status": adjudication[key]["status"],
        })
    return qs
