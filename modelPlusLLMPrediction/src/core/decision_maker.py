"""
mil_shield/src/core/decision_maker.py
Combine PolicyEngine deterministic checks with LLM reasoning for final decision.
"""

from typing import Dict


class DecisionMaker:
    def __init__(self, policy_engine, llm_agent):
        self.policy = policy_engine
        self.llm = llm_agent

    def decide(self, event) -> Dict:
        # Deterministic policy first
        det = self.policy.immediate_decision(event)
        if det is not None:
            reason = f"Deterministic policy produced '{det}' based on configured thresholds."
            return {"action": det, "target": event.get("src_ip"), "reason": reason}

        # Else call LLM
        llm_out = self.llm.reason(event)
        action = llm_out.get("action")
        target = llm_out.get("target", event.get("src_ip"))
        reason = llm_out.get("reason", "")

        # Validate action
        allowed = {"Block IP", "Quarantine", "Escalate to Commander", "Ignore"}
        if action not in allowed:
            # Escalate on unexpected output
            return {
                "action": "Escalate to Commander",
                "target": target,
                "reason": "LLM returned unknown action; escalate for human review."
            }

        return {"action": action, "target": target, "reason": reason}
