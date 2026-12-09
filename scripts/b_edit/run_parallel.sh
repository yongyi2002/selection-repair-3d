#!/usr/bin/env bash
# Launch several b_train configs in parallel (4 torch threads each) and show progress.
# Usage (repository root): bash scripts/b_edit/run_parallel.sh RUNS_DIR CONFIG.json [CONFIG.json ...]
# Logs go to RUNS_DIR/logs/<config name>.log. The script waits for all runs and
# exits non-zero if any run failed.
set -u
runs="$1"; shift
mkdir -p "$runs/logs"
export PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
pids=(); names=()
for cfg in "$@"; do
  name=$(basename "$cfg" .json)
  python -m srepair.edit.b_train --config "$cfg" > "$runs/logs/$name.log" 2>&1 &
  pids+=($!); names+=("$name")
  echo "started $name (pid $!)"
done
while true; do
  alive=0
  for i in "${!pids[@]}"; do kill -0 "${pids[$i]}" 2>/dev/null && alive=$((alive + 1)); done
  date '+%H:%M:%S'
  for name in "${names[@]}"; do
    printf '  %-40s %s\n' "$name" "$(grep -E '"step"|"updates"|\[val\]|Error' "$runs/logs/$name.log" | tail -n 1 | cut -c1-90)"
  done
  [ "$alive" -eq 0 ] && break
  sleep 60
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "OK   ${names[$i]}"; else echo "FAIL ${names[$i]} (see $runs/logs/${names[$i]}.log)"; status=1; fi
done
exit $status
