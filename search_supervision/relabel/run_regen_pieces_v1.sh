#!/bin/bash
notify() { :; }   # internal notifier removed
# F278 (b) data driver (Lead 08:23 (a3), (a2) fallback): runs run_regen_data_v2.sh piece by piece (r78r1s0 x 4 yards, f82n16s0 x 16 yards), then the 2 final assemblies.
# Starts only after the flag file $N/REVIEWER1_READ_REGEN_TESTS exists (written by the worker when Reviewer 1's read is relayed). Each piece starts only while at most ONE lh_* container with
# --cpus 16 runs (a3), or once the g41 driver has logged 'g41 driver end' (a2: the f59 16 are free); every piece also passes cpu_budget_wait 8 (48) inside the runner.
# Skips a piece whose relabel and recover logs both end with their DONE line. Never stops anything; never changes RES_F59. usage: [DRY=1] bash run_regen_pieces_v1.sh
N=${FLAMBE_ROOT}/research/01_docs/think_1129/f271_1129; G=${FLAMBE_ROOT}/research/02_experiments/gate2; O=${FLAMBE_DATA}/flambe_oa3/regen_v1; L=$N/regen_pieces.log
DL=${FLAMBE_SCRATCH}/flambe_cache/f271_gates/g41v6/driver.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $L; }
n16() { local ids; ids=$(docker ps --format '{{.ID}} {{.Names}}' | awk '$2 ~ /^lh_/ {print $1}'); [ -z "$ids" ] && { echo 0; return; }; docker inspect --format '{{.HostConfig.NanoCpus}}' $ids | awk '$1 >= 16e9 {n++} END {print n + 0}'; }
g41end() { grep -q "g41 driver end" $DL 2>/dev/null; }
P=""; for y in $(ls $G/r78/round1/s0/fly/tracks_s0); do P="$P r78r1s0:$y"; done; for y in $(ls $G/f82/n16_v1/s0/fly/tracks_s0); do P="$P f82n16s0:$y"; done
log "start: $(echo $P | wc -w) pieces; flag $([ -e $N/REVIEWER1_READ_REGEN_TESTS ] && echo present || echo absent); lh 16-CPU steps now $(n16); g41 end $(g41end && echo yes || echo no)"
[ "${DRY:-0}" = 1 ] && { for p in $P; do echo "DRY: piece ${p%%:*} ${p##*:}"; done; log "DRY: would run the pieces above, then run_regen_data_v2.sh r78r1s0 and f82n16s0 (final assembly)"; exit 0; }
until [ -e $N/REVIEWER1_READ_REGEN_TESTS ]; do sleep 60; done; log "flag present: Reviewer 1 read relayed"
for p in $P; do
  t=${p%%:*}; y=${p##*:}
  grep -q "^OA_RELABEL_DONE " $O/relabel_${t}_$y.log 2>/dev/null && grep -q "^OA_RECOVER_DONE " $O/recover_${t}_$y.log 2>/dev/null && { log "$t $y: done before, skipped"; continue; }
  w=0; until g41end || [ $(n16) -le 1 ]; do [ $w = 0 ] && log "$t $y: waits (two 16-CPU chain steps run)"; w=1; sleep 60; done
  log "$t $y: start (lh 16-CPU steps $(n16), g41 end $(g41end && echo yes || echo no))"; bash $N/run_regen_data_v2.sh $t $y; log "$t $y: rc $?"
done
for t in r78r1s0 f82n16s0; do bash $N/run_regen_data_v2.sh $t; log "final assembly $t: rc $? ($(grep -h '^OA_RELABEL_DONE\|^OA_RECOVER_DONE' $O/relabel_$t.log $O/recover_$t.log | cut -c1-160 | tr '\n' ' '))"; done
for m in "Reviewer 1" FLAMBE-Lead; do notify "$m" "Worker $(date +%H:%M): F278 (b) data run ended; see $L and $O (dag_oa_/rec_oa_ r78r1s0 / f82n16s0)." > /dev/null 2>&1; done
