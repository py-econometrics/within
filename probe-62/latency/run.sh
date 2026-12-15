#!/bin/sh
# Prototype for inflight#62: the stop-latency campaign, one config after another.
set -e
cd "$(dirname "$0")/.."
H=harness/target/release/harness-62
for cfg in "difficult:10000000 4 default" "difficult:10000000 4 schwarz" "difficult:10000000 1 default" "difficult:10000000 1 schwarz" "slopes:1000000 4 default" "random:10000000 4 default"; do
  set -- $cfg
  python3 stops.py $H $1 $2 $3 40 latency/stops-inner.jsonl
done
echo campaign done >> latency/stops-inner.jsonl.progress
