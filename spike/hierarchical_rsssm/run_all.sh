#!/usr/bin/env bash
# Run the spike's fits one after another; commit and push each report as it lands,
# so a reclaimed container loses at most the fit in flight. Fits run alone, so the
# recorded run times are not inflated by the push gates.
#   bash spike/hierarchical_rsssm/run_all.sh "target:1" "target:2" ...   (variant:seed[:lapse])
set -u
cd "$(git rev-parse --show-toplevel)"
LOG=spike/hierarchical_rsssm/results/run_all.log
push() {
  for i in 1 2 3 4; do
    git push -u origin 957-spike-hierarchical-rsssm >> "$LOG" 2>&1 && return 0
    sleep $((2 ** i))
  done
  echo "PUSH FAILED" >> "$LOG"
}
for job in "$@"; do
  IFS=: read -r variant seed lapse <<< "$job"
  extra=""
  [ "${lapse:-}" = "lapse" ] && extra="--lapse"
  echo "=== $(date -u +%FT%TZ) start $job" >> "$LOG"
  uv run --with 'nutpie>=0.16.10,<1' python spike/hierarchical_rsssm/fit.py \
     --seed "$seed" --variant "$variant" $extra >> "$LOG" 2>&1
  echo "=== $(date -u +%FT%TZ) end $job (exit $?)" >> "$LOG"
  git add spike/hierarchical_rsssm >> "$LOG" 2>&1
  git commit -q -m "spike(#957): results for $job" \
     -m "Throwaway spike of the hierarchical RSSSM plan; not for merging." >> "$LOG" 2>&1
  push
done
echo "=== $(date -u +%FT%TZ) all done" >> "$LOG"
