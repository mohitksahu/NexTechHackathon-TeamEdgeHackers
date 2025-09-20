#!/usr/bin/env python3
"""
mil_shield/src/main.py
Entry point for the MIL SHIELD terminal daemon (starter).
Usage:
  - Read one JSON event from a file:
      python3 src/main.py --file data/samples/sample_input.json
  - Read one JSON event from stdin:
      cat data/samples/sample_input.json | python3 src/main.py --stdin
"""

import argparse
import json
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.preprocessor import Preprocessor
from core.policy_engine import PolicyEngine
from core.llm_agent import LLMAgent
from core.decision_maker import DecisionMaker
from network_io.logger import NetworkLogger


def run_once(event_json):
    pre = Preprocessor()
    evt = pre.normalize(event_json)

    policy = PolicyEngine(config_path="../configs/thresholds.yaml")
    llm = LLMAgent(config_path="../configs/llm_config.yaml")
    dec = DecisionMaker(policy_engine=policy, llm_agent=llm)

    action = dec.decide(evt)
    logger = NetworkLogger(log_path="../logs/network.log")
    logger.append_entry({"input": evt, "decision": action})
    print(json.dumps(action, indent=2))
    return action


def main():
    parser = argparse.ArgumentParser(description="MIL SHIELD daemon (starter).")
    parser.add_argument("--stdin", action="store_true", help="Read single JSON event from stdin")
    parser.add_argument("--file", type=str, help="Read event JSON from file")
    args = parser.parse_args()

    if args.stdin:
        raw = sys.stdin.read()
        if not raw.strip():
            print("No input received on stdin.")
            return
        data = json.loads(raw)
        run_once(data)
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            data = json.load(f)
        run_once(data)
    else:
        print("No input provided. Use --stdin or --file.")
        parser.print_help()


if __name__ == "__main__":
    main()
