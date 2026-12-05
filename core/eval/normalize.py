"""Turn raw model replies into a value in the question's unit."""
from __future__ import annotations

import json
import re

RULES_VERSION = "v1"


def _last_json(text: str):
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text or ""))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return None


def _to_unit(val, unit_given: str, unit_wanted: str):
    u = (unit_given or "").lower().replace(" ", "")
    if unit_wanted == "ms":
        if u in ("s", "sec", "seconds") or (val is not None and val < 3):
            return val * 1000, "seconds->ms"
        if u in ("smallboxes", "boxes", "mm"):
            return val * 40, "small boxes->ms (25 mm/s)"
    return val, None


def normalize(raw: str, unit_wanted: str) -> dict:
    j = _last_json(raw)
    if j is None:
        low = (raw or "").lower()
        if any(w in low for w in ("i can't", "i cannot", "unable to", "not able to")):
            return {"status": "refused", "value": None, "rule": "refusal text"}
        return {"status": "unparseable", "value": None, "rule": "no json"}
    measurable = j.get("measurable", True)
    conf = j.get("confidence")
    v = j.get("value")
    if measurable is False or v is None:
        return {"status": "abstained", "value": None, "confidence": conf, "rule": "measurable=false"}
    if isinstance(v, str):
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", v)]  # intervals are never negative
        if not nums:
            return {"status": "unparseable", "value": None, "rule": "no number"}
        v, rule = (sum(nums[:2]) / len(nums[:2]), "range midpoint") if len(nums) > 1 else (nums[0], "string number")
    else:
        v, rule = float(v), None
    v, conv = _to_unit(v, j.get("unit"), unit_wanted)
    return {"status": "answered", "value": v, "confidence": conf, "rule": conv or rule}
