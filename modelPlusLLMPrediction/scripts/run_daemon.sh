#!/usr/bin/env bash
# mil_shield/scripts/run_daemon.sh
# Start the mil_shield daemon (starter). Example:
# ./scripts/run_daemon.sh --file data/samples/sample_input.json

python3 src/main.py "$@"
