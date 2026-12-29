#!/bin/bash
# Runs every step in order. Logs go to logs/.
set -e
cd "$(dirname "$0")/scripts"
mkdir -p ../logs
for step in get_data convert_bf16 extract_all probe phase12 screen steer; do
  echo "$(date +%T) $step"
  python "$step.py" > "../logs/$step.log" 2>&1 || { echo "$step failed, see logs/$step.log"; exit 1; }
done
