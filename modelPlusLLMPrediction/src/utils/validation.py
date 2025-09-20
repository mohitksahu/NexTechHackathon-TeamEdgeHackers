"""
mil_shield/src/utils/validation.py
Very small event schema validator for starter use.
"""

def validate_event_schema(evt):
    required = ["event_id", "timestamp", "src_ip", "dst_ip", "rf", "ae"]
    missing = [k for k in required if k not in evt]
    if missing:
        return False, f"Missing keys: {missing}"
    # Basic nested checks
    if not isinstance(evt.get("rf"), dict) or "confidence" not in evt.get("rf"):
        return False, "Invalid rf structure"
    if not isinstance(evt.get("ae"), dict) or "anomaly_score" not in evt.get("ae"):
        return False, "Invalid ae structure"
    return True, "ok"
