#!/bin/bash
notify() { :; }   # internal notifier removed
# g41 driver v4 (Lead 07:33 RAM trigger): new file from run_g41_v3.sh (not changed). Change only: before each NEW yard, wait while MemAvailable < RAM_MIN_GB (20) GiB; logs it and mails the Lead + Reviewer 1 once per pause; running yards are never stopped. v3 header follows.
# g41 driver v3 (Direction C167 via Lead 03:25: one fresh 41-yard re-pass after the step-0 fix): new file from run_g41_v2.sh cfeee28c (not changed). Changes only: runner
#   run_gates_v6.sh 1ce516c3 (oa_gates_v6.py 7a838239 = v5 + one fixed integrator step before every flight), tag g41v6 and out dir f271_gates/g41v6 (fresh). v2 header follows.
# g41 driver v2 (Lead 21:54, F278 gates v5 = YES): new file from run_g41_v1.sh bf04069c (not changed). Changes only: runs run_gates_v5.sh a59a743c (oa_gates_v5.py 9b719580 = v4 + W0
#   tracks kept) for the yards NOT yet started (a yard with a g41 gates.log is skipped: the 8 begun on v4 keep running and get a W0-only re-fly later); pauses new yards while
#   /scratch free < 8 GiB (logs it, mails the Lead + Reviewer 1 once). v1 header follows.
# F271 41-yard G2+G3 pass at 300 s (Amendment 3 590e9ecb; Lead 19:3x; worker 11-29). Driver for run_gates_v4.sh (oa_gates_v4.py), CPU only, 2 CPUs per yard, tag g41.
# CPU reserve: the chain's containers (lh_*) peaked at 32 CPUs over all logged launches (ours+new max 32 [measured from chain logs]); this driver keeps ALL f59_* containers
#   (ours, incl. this pass) <= RES_F59=16 CPUs, so f59 16 + chain 32 <= the 48 budget and a chain launch never waits on us; each yard also goes through cpu_budget_wait (48).
# Yards = the 41 stream yards (the HIST cache stream dirs); syn_034-037 read starts.json from gate2/syn_03x_v4 (YARD_DIRS, as the trainers' YARD_DIRS). Skips a yard whose
#   g41 gates.log already ends in rc. Never stops or changes any other container. usage: [DRY=1] bash run_g41_v3.sh [yard ...]   (default: all 41; DRY=1 logs the launches only, to $O/driver.log)
R=${FLAMBE_ROOT}; N=$R/research/01_docs/think_1129/f271_1129; O=${FLAMBE_SCRATCH}/flambe_cache/f271_gates/g41v6; RES_F59=${RES_F59:-16}; mkdir -p $O
YS=${*:-$(ls ${FLAMBE_SCRATCH}/flambe_cache/f100_hist_dt10_v1/stream)}; [ $# -gt 0 ] || [ "$(echo $YS | wc -w)" = 41 ] || { echo "refused: not 41 stream yards"; exit 1; }
f59sum() { local ids; ids=$(docker ps --format '{{.ID}} {{.Names}}' | awk '$2 ~ /^f59_/ {print $1}'); [ -z "$ids" ] && { echo 0; return; }; docker inspect --format '{{.HostConfig.NanoCpus}}' $ids | awk '{s += ($1 > 0) ? $1 / 1e9 : 128} END {printf "%g\n", s}'; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $O/driver.log; }
log "g41 start: $(echo $YS | wc -w) yards, RES_F59 $RES_F59, gates $(md5sum < $N/oa_gates_v6.py | cut -c1-8), runner $(md5sum < $N/run_gates_v6.sh | cut -c1-8) (driver v4, RAM_MIN_GB ${RAM_MIN_GB:-20})"
for y in $YS; do
  [ -e $O/$y/gates.log ] && { log "$y: already started (v4 or earlier v5), skipped by driver v2"; continue; }   # v2
  while [ $(df -BG --output=avail /scratch | tail -1 | tr -dc 0-9) -lt 8 ]; do [ -e $O/scratch_low_mailed ] || { log "PAUSE: /scratch free < 8 GiB before $y"; [ "${DRY:-0}" = 1 ] || for t in FLAMBE-Lead "Reviewer 1"; do notify "$t" "Worker g41 driver v2 $(date +%H:%M): /scratch free < 8 GiB; new yards paused before $y (running yards continue)." > /dev/null 2>&1; done; touch $O/scratch_low_mailed; }; sleep 300; done   # v2
  while [ $(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) -lt ${RAM_MIN_GB:-20} ]; do [ -e $O/ram_low_mailed ] || { log "PAUSE: MemAvailable < ${RAM_MIN_GB:-20} GiB before $y"; [ "${DRY:-0}" = 1 ] || for t in FLAMBE-Lead "Reviewer 1"; do notify "$t" "Worker g41 driver v4 $(date +%H:%M): RAM available < ${RAM_MIN_GB:-20} GiB; new F271 yards paused before $y (running yards continue)." > /dev/null 2>&1; done; touch $O/ram_low_mailed; }; sleep 60; done; rm -f $O/ram_low_mailed   # v4
  while [ $(awk -v s="$(f59sum)" -v r=$RES_F59 'BEGIN {print (s + 2 <= r) ? 1 : 0}') = 0 ]; do sleep 60; done
  YD=""; case $y in syn_034|syn_035|syn_036|syn_037) YD=$y:${y}_v4;; esac
  [ "${DRY:-0}" = 1 ] && { log "DRY $y: would launch YARD_DIRS=$YD run_gates_v6.sh $y g41v6 (f59 sum $(f59sum))"; continue; }
  YARD_DIRS=$YD nohup bash $N/run_gates_v6.sh $y g41v6 > /dev/null 2>&1 &
  while :; do docker ps --format '{{.Names}}' | grep -qx f59_oa_g41v6_$y && break; tail -1 $O/$y/gates.log 2>/dev/null | grep -q '^rc' && break; sleep 2; done
  log "$y: launched (f59 sum now $(f59sum))"
done
log "g41: all launched; waiting for the last yards"
wait; log "g41 driver end"
