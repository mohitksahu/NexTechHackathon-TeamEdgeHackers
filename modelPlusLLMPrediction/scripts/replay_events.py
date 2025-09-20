#!/usr/bin/env python3
"""
mil_shield/scripts/replay_events.py
Replay events (single JSON or list) by calling src/main.py per event.
Usage:
  python3 scripts/replay_events.py data/samples/sample_input.json
"""

import argparse
import json
import subprocess

def replay(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        events = json.load(f)

    if isinstance(events, dict):
        events = [events]

    for e in events:
        p = subprocess.run(["python3", "src/main.py", "--stdin"], input=json.dumps(e).encode("utf-8"))
        print(f"replayed event, exit {p.returncode}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="JSON file containing event or list of events")
    args = parser.parse_args()
    replay(args.file)
