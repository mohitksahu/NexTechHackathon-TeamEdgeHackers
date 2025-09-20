"""
mil_shield/src/utils/time_utils.py
Tiny helpers for ISO timestamps.
"""

from datetime import datetime, timezone


def parse_iso(ts):
    try:
        # Accept either 'YYYY-MM-DDTHH:MM:SSZ' or offset forms
        if ts is None:
            return None
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        return datetime.fromisoformat(ts)
    except Exception:
        return None


def minutes_between(t1, t2):
    if not t1 or not t2:
        return None
    diff = abs((t2 - t1).total_seconds())
    return diff / 60.0
