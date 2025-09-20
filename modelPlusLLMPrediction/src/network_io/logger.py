"""
mil_shield/src/io/logger.py
Append-only network log writer. Each line is a JSON entry with a UTC timestamp.
"""

import json
import time
import os


class NetworkLogger:
    def __init__(self, log_path="logs/network.log"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def append_entry(self, obj):
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "entry": obj}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
