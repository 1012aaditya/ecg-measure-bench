"""Turn raw model replies into a value in the question's unit."""
from __future__ import annotations

import json
import re

RULES_VERSION = "v2"  # v2: yes/no and count answers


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


YES = ("yes", "true", "y")
NO = ("no", "false", "n")


def _to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        w = v.strip().lower().rstrip(".")
        if w in YES:
            return True
        if w in NO:
            return False
    return None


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
    if unit_wanted == "yes/no":
        b = _to_bool(v)
        if b is None:
            return {"status": "unparseable", "value": None, "rule": "not yes/no"}
        return {"status": "answered", "value": b, "confidence": conf, "rule": None}
    if isinstance(v, str):
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", v)]  # intervals are never negative
        if not nums:
            return {"status": "unparseable", "value": None, "rule": "no number"}
        v, rule = (sum(nums[:2]) / len(nums[:2]), "range midpoint") if len(nums) > 1 else (nums[0], "string number")
    else:
        v, rule = float(v), None
    v, conv = _to_unit(v, j.get("unit"), unit_wanted)
    if unit_wanted == "count":
        if abs(v - round(v)) > 1e-9:
            return {"status": "answered", "value": v, "confidence": conf, "rule": "non-integer count"}
        v = int(round(v))
    return {"status": "answered", "value": v, "confidence": conf, "rule": conv or rule}
