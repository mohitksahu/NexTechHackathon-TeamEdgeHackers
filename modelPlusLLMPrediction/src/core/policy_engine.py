"""
mil_shield/src/core/policy_engine.py
Simple deterministic policies using thresholds.yaml.
"""

import yaml


class PolicyEngine:
    def __init__(self, config_path="configs/thresholds.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        self.rf_block_conf = cfg.get("rf_block_confidence", 0.95)
        self.rf_quarantine_conf = cfg.get("rf_quarantine_confidence", 0.70)
        self.ae_block_score = cfg.get("ae_block_score", 0.85)
        self.ae_quarantine_score = cfg.get("ae_quarantine_score", 0.40)
        self.failed_window = cfg.get("failed_login_window_minutes", 10)
        self.failed_threshold = cfg.get("failed_login_threshold", 10)

    def immediate_decision(self, event):
        """
        Return an immediate deterministic action string or None to defer to LLM.
        Allowed immediate returns: "Block IP", "Quarantine", "Ignore", None
        """
        rf_conf = float(event.get("rf", {}).get("confidence", 0.0))
        ae_score = float(event.get("ae", {}).get("anomaly_score", 0.0))

        # High-confidence block
        if rf_conf >= self.rf_block_conf and ae_score >= self.ae_block_score:
            return "Block IP"

        # High failed login counts heuristic
        failed_count = 0
        for h in event.get("event_history", []):
            if h.get("event") == "failed_login":
                try:
                    failed_count += int(h.get("count", 0))
                except Exception:
                    pass

        if failed_count >= self.failed_threshold and rf_conf >= self.rf_quarantine_conf:
            return "Block IP"

        # Quarantine threshold
        if rf_conf >= self.rf_quarantine_conf or ae_score >= self.ae_quarantine_score:
            return "Quarantine"

        # Benign heuristics
        if rf_conf < 0.30 and ae_score < 0.30 and failed_count == 0:
            return "Ignore"

        # Otherwise defer to LLM
        return None
