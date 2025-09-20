"""
mil_shield/src/core/preprocessor.py
Normalize and validate incoming JSON events.
"""

import copy
from utils.validation import validate_event_schema


class Preprocessor:
    def __init__(self):
        pass

    def normalize(self, event):
        e = copy.deepcopy(event)

        # Ensure required top-level fields exist
        e.setdefault("event_id", "unknown")
        e.setdefault("timestamp", None)
        e.setdefault("src_ip", None)
        e.setdefault("dst_ip", None)
        e.setdefault("rf", {"label": None, "confidence": 0.0})
        e.setdefault("ae", {"anomaly_score": 0.0})
        e.setdefault("event_history", [])
        e.setdefault("meta", {})

        # Normalize numeric fields
        try:
            e["rf"]["confidence"] = float(e["rf"].get("confidence", 0.0))
        except Exception:
            e["rf"]["confidence"] = 0.0
        try:
            e["ae"]["anomaly_score"] = float(e["ae"].get("anomaly_score", 0.0))
        except Exception:
            e["ae"]["anomaly_score"] = 0.0

        # Validate schema (light)
        ok, msg = validate_event_schema(e)
        if not ok:
            # Attach a validation error marker in meta
            e.setdefault("meta", {})
            e["meta"]["validation_error"] = msg

        return e
