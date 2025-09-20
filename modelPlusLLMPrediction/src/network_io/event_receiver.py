"""
mil_shield/src/io/event_receiver.py
Simple functions to read events from stdin or a file.
"""

import sys
import json


def read_from_stdin():
    raw = sys.stdin.read()
    if not raw:
        return None
    return json.loads(raw)


def read_from_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
