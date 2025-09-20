"""
mil_shield/src/io/action_dispatcher.py
Prepare action payloads for enforcement systems.
This module does NOT execute system commands by design.
"""

import json


class ActionDispatcher:
    def __init__(self, endpoint=None):
        # endpoint is informational (where enforcement would be called)
        self.endpoint = endpoint

    def prepare_payload(self, action_json):
        """
        Return a payload for the enforcement system.
        Caller is responsible for authenticating and executing the action.
        """
        payload = {
            "enforce_to": self.endpoint or "security-enforcer",
            "action": action_json
        }
        # Return JSON string and object
        return json.dumps(payload), payload
