#!/usr/bin/env bash
# S4SB sheets v1 (Lead 09:32 (2), step shS4): new file from run/lead_ny_landing_frames_anycard_v2.sh 660c61e2 (not changed), made by research/01_docs/think_1130/mk_s4sb_sheets_v1.py.
#   The 10 S4SB s0 landings (f88_render_frames_v1.py c3faa531, unchanged) + 20 sampled A2 (f88_render_a2_v1.py, A2-centred; sample s4sb_a2_sample_v1.json 47e9f577, random.Random(0)).
#   No clock guard. Out gate2/newyard_score/frames_s4sb, container lh_nysh, done S4SB_SHEETS_DONE. usage: CARD=<0|1> [DRY=1] setsid nohup bash run/lead_ny_s4sb_sheets_anycard_v1.sh. landing v2 header follows.
# v2 (Lead 23:36 F211; worker 11-26 23:5x): new file from lead_ny_landing_frames_anycard_v1.sh 2f00b9ab (not changed). Changes: (1) the container runs '{ $CMD; } >> /o/render.log': in v1 the redirect bound only to the LAST tool run of 'a && b && c', so the first two runs' F88_RENDER_DONE lines went to the detached container's stdout and the 20:11 check counted 1 of 3 (all 9 sheets were written); (2) out dir and log gate2/newyard_score/<OUT_TAG> (default frames_v2; v1's frames_v1 kept).
# New-yard landing frames v1 (Lead 08:36 F198; Reviewer 1 08:32, Am16: the sheets of every new-yard landing before any line leaves; worker 11-26 10:4x). New file from run/lead_body1_frames_anycard_v1.sh a5e0048c (not changed).
#   Same render tool research/01_docs/f88_1121/f88_render_frames_v1.py c3faa531 (one sheet per SUCCESSFUL flight of an eval dir: start frame + every 10th state from 3 s before score.py's t_success to 1 s after).
#   Changes: (1) eval dirs = gate2/newyard_score/eval_NY_<MODEL>_<yard> listed in DIRS='<label>:<eval dir> ...' (default the three with landings: LH_syn_203, BODY_syn_203, BODY_syn_204; LH on syn_204 has none),
#   each dir's successful ids checked against EXPECT (default Reviewer 1's 9: LH syn_203 g125 g208 g240 g399; BODY syn_203 g083 g192; BODY syn_204 g045 g091 g352), refused on any difference;
#   (2) ${FLAMBE_ROOT}_yards_f140 mounted read-only (the new-yard links point there); (3) CARD 0/1 only; guards on this card only; lab re-read 3 min after the launch; (4) out gate2/newyard_score/frames_v1/<label>,
#   container lh_nyfr, log gate2/newyard_score/frames_v1.log, done line FRAMES_DONE with the sheet count (expected 9). Card [projection]: about 1 min per sheet + load, about 10-15 card-min.
# usage: CARD=<0|1> [DIRS='...'] [EXPECT='...'] [DRY=1] setsid nohup bash run/lead_ny_landing_frames_anycard_v1.sh
case "${CARD:-}" in 0) DEV=/dev/nvidia2;; 1) DEV=/dev/nvidia3;; *) echo "refused: CARD=<0|1> required (L40S only)"; exit 1;; esac   # FLAMBE_CARDMAP
labon() { local u; u=$(nvidia-smi -i $CARD --query-gpu=uuid --format=csv,noheader | tr -d ' '); nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | while IFS=, read g p m; do [ "$g" = "$u" ] || continue; o=$(ps -o user= -p $p 2>/dev/null | tr -d ' '); [ "$o" = "$(id -un)" ] || echo "${o:-?}:${m}MiB"; done | tr '\n' ' '; }   # ny frames
if grep -v FLAMBE_CARDMAP "$0" | grep -qE '/dev/nvidia[0-9]'; then echo "refused: a literal /dev/nvidiaN outside the card map lines"; exit 1; fi   # FLAMBE_CARDMAP
ctrs_on_dev() { for c in $(docker ps --format '{{.Names}}'); do docker inspect -f '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' $c 2>/dev/null | grep -qw "$DEV" && echo $c; done; }   # FLAMBE_CARDMAP
same_card_pids() { while read p _; do [ "$(awk '/^PPid/ {print $2}' /proc/$p/status 2>/dev/null)" = "$$" ] && continue; c=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CARD=//p'); [ "${c:-0}" = "$CARD" ] && echo $p; done; }   # skips this script's own pipeline subshells (same argv)   # FLAMBE_CARDMAP
# C13 + F112 landing frames v1 (Lead 11-23 07:0x, for Reviewer 1: C13 stepped landings (7 unseen, 51 trained) and the F112 M / S / D landings have no
#   frame sheets yet; order C13, D, S, M). New file from lead_f112_frames_v1.sh a4d7603f (never run); changes: eval_C13 added FIRST, out dir
#   gate2/stepped_v2b/frames_F112C13/{C13,LHD,LHS,LHM}, container f112c13fr, log frames_F112C13.log, sheet count 58 + 76 = 134 (~20-35 min). From
#   run/lead_lh1_frames_v1.sh c1214a55 (not changed). Changes: no sample step: the render tool (f88_render_frames_v1.py c3faa531, unchanged; it renders
#   EVERY success of a check dir) runs on the three full dirs in order D, S, M: gate2/stepped_v2b/eval_LHD (11 successes), eval_LHS (26), eval_LHM (39)
#   = 76 sheets, out gate2/stepped_v2b/frames_F112/{LHD,LHS,LHM}; container f112frames; CPU budget helper v2 (946b8258); runs ALONE on the card: refuses
#   while any c13 / st_syn_ / w122 / rst_ / b2_ container is up (Reviewer 1 / Direction C35 measured-peak rule: nothing beside), and must end by 07:30
#   (refuses to start after 07:00; the cap watcher's 07:45 GIVE_BACK is the backstop). Card: smi $CARD = $DEV only. Cost [projection]: 76 sheets,
#   one splat load per yard per dir, ~10-20 min.
# usage: [DRY=1] setsid nohup bash run/lead_f112_frames_v1.sh
set -uo pipefail
DRY=${DRY:-0}; R=${FLAMBE_ROOT}; T=$R/terra; G=$R/research/02_experiments/gate2; D=$R/research/01_docs/design_1121; L=/usr/lib/x86_64-linux-gnu
DS=$R/research/01_docs/f88_1121/f88_render_frames_v1.py; DA=$R/research/01_docs/think_1130/f88_render_a2_v1.py; NS=$G/newyard_score; OT=${OUT_TAG:-frames_s4sb}; O=$NS/$OT; LOG=$NS/$OT.log; CN=lh_nysh; NYR=${FLAMBE_ROOT}_yards_f140   # s4sb sheets
DIRS=${DIRS:-"S4SB_syn_201:eval_NY_S4SB_syn_201_d4 S4SB_syn_204:eval_NY_S4SB_syn_204_d4 S4SB_syn_206:eval_NY_S4SB_syn_206_d4 S4SB_syn_208:eval_NY_S4SB_syn_208_d4 S4SB_syn_210:eval_NY_S4SB_syn_210_d4"}; EXPECT=${EXPECT:-"S4SB_syn_201:g362,g399 S4SB_syn_204:g285 S4SB_syn_206:g071,g370 S4SB_syn_208:g113,g129,g246,g340 S4SB_syn_210:g360"}   # s4sb sheets: the 10 landings
A2IDS=${A2IDS:-"eval_NY_S4SB_syn_201_d4:g060,g229,g328,g399 eval_NY_S4SB_syn_202_d4:g074,g281 eval_NY_S4SB_syn_204_d4:g285 eval_NY_S4SB_syn_205_d4:g090,g281 eval_NY_S4SB_syn_206_d4:g354,g370 eval_NY_S4SB_syn_208_d4:g076,g113,g129,g246,g340,g382,g395 eval_NY_S4SB_syn_210_d4:g127,g360"}   # s4sb sheets: the 20 sampled A2 (s4sb_a2_sample_v1.json 47e9f577)
chk() { [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "md5 mismatch: $1"; exit 1; }; }
chk $DS c3faa531cd20447e23e4ac95430367f5; chk $DA 2aa9a4ba8c2c1e8dd239c7852e776860   # s4sb sheets
NEXP=0; for d in $DIRS; do lab=${d%%:*}; ed=$NS/${d#*:}; ls $ed/eval_*.json > /dev/null 2>&1 || { echo "refused: $ed has no eval json"; exit 1; }   # ny frames: successes must equal EXPECT
  got=$(python3 -I -c "import json,glob,sys; print(','.join(sorted(f['id'] for p in glob.glob(sys.argv[1] + '/eval_*.json') for f in json.load(open(p))['flights'] if f['success'])))" $ed)
  want=$(for e in $EXPECT; do [ "${e%%:*}" = "$lab" ] && echo ${e#*:}; done | tr ',' '\n' | sort | paste -sd,); [ "$got" = "$want" ] || { echo "refused: $lab successes '$got' != expected '$want'"; exit 1; }
  NEXP=$((NEXP + $(echo $got | tr ',' '\n' | grep -c .))); done; NL=$NEXP; for a in $A2IDS; do ls $NS/${a%%:*}/tracks_*/ > /dev/null 2>&1 || { echo "refused: no tracks in $NS/${a%%:*}"; exit 1; }; NEXP=$((NEXP + $(echo ${a#*:} | tr ',' '\n' | grep -c .))); done   # s4sb sheets: + A2 sheets
true   # s4sb sheets: no clock guard (the chain's WINDOW rules decide)
FREE=$(nvidia-smi -i $CARD --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9); [ -n "$FREE" ] && [ "$FREE" -ge 10240 ] || [ "$DRY" = 1 ] || { echo "refused: smi $CARD free memory ${FREE:-?} MiB < 10240 MiB (10 GB)"; exit 1; }   # t16 frames   # Lead 11-22: all 35 successes of stepped2 F92 (Reviewer 1 asked for 7 of them)
[ "$DRY" = 1 ] || { ctrs_on_dev | grep -q . && { echo "refused: a container is up on this card ($DEV): $(ctrs_on_dev | tr '\n' ' ')"; exit 1; }; }   # ny frames: this card only (skipped in DRY)   # BODY frames v1 (Lead 11-25 01:3x, Reviewer 1 #6203 + C35): beside ONLY the y10 s0 training lh_y10a_main; measured card 0 used 12,701 MiB with it at 01:3x (body-trainer peak 30.8 GB worst case) + this job need 8192 + 2048 margin <= 46,068; the existing 30-s watchdog below stops this container if used > 45,056 MiB
[ -e $O ] && { echo "$O exists (fresh dir required)"; exit 1; }
[ "$(df --output=avail -BG /project | tail -1 | tr -dc 0-9)" -ge 20 ] || { echo "df /project < 20 GB"; exit 1; }
CMD=""; for d in $DIRS; do CMD="${CMD:+$CMD && }python3 /s/f88_render.py /g2/newyard_score/${d#*:} ${d%%:*} /o/${d%%:*}"; done; for a in $A2IDS; do l=${a%%:*}; l=${l#eval_NY_}; l=${l%_d4}; CMD="$CMD && python3 /s/f88_a2.py /g2/newyard_score/${a%%:*} $l /o/${l}_A2 ${a#*:}"; done   # s4sb sheets
if [ "$DRY" = 1 ]; then echo "DRY: card smi $CARD = $DEV (the only --device); smi $CARD free now $FREE MiB (refuses < 10240); used $(nvidia-smi -i $CARD --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9) MiB (frames stopped if used > 45056)"
  echo "DRY: guards passed (md5 render c3faa531; successes = EXPECT in every dir ($NL landing sheets) + $((NEXP - NL)) A2 sheets (A2 tool ${DA##*/} md5 checked); no clock guard; no container on the card; $O absent; df >= 20); lab now: $(labon | sed 's/^ *$/none/')"; echo "DRY: GPU $CN need 8192 big 0 --cpus 4 (+ $NYR ro) : $CMD"; echo "DRY: done key line S4SB_SHEETS_DONE <n> sheets (expected $NEXP)"; exit 0; fi
mkdir -p $O   # f112 frames: no sample step (all successes)
log() { echo "[ny frames] $(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
notify() { :; }   # internal notifier removed
die() { log "STOP: $*"; notify "Worker new-yard landing frames STOPPED: $*"; exit 1; }
[ "$(md5sum < $R/run/gpuN_lock_v1.sh | cut -d" " -f1)" = ab65c48d99114f4f60e6f5fcfba224f8 ] || { echo "refused: gpuN_lock_v1.sh md5"; exit 1; }; GPU_IDX=$CARD; . $R/run/gpuN_lock_v1.sh; [ "$(md5sum < $R/run/flambe_cpu_budget_v2.sh | cut -d" " -f1)" = 946b825841191e7088075e2499a6cf99 ] || { echo "refused: cpu budget v2 md5"; exit 1; }; . $R/run/flambe_cpu_budget_v2.sh
DRV=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/){print $i; exit}}' /proc/driver/nvidia/version)
GPU="--device=$DEV --device=/dev/nvidiactl --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools -e CUDA_VISIBLE_DEVICES=0 -e TORCHDYNAMO_DISABLE=1 -e OMP_NUM_THREADS=3 -e MKL_NUM_THREADS=3 -e LD_LIBRARY_PATH=/usr/local/lib:/opt/acados/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
 -v $L/libcuda.so.$DRV:/usr/local/lib/libcuda.so.1:ro -v $L/libcuda.so.$DRV:/usr/local/lib/libcuda.so:ro -v $L/libnvidia-ptxjitcompiler.so.$DRV:/usr/local/lib/libnvidia-ptxjitcompiler.so.1:ro
 -v $L/libnvidia-nvvm.so.$DRV:/usr/local/lib/libnvidia-nvvm.so.4:ro -v $L/libnvidia-nvvm.so.$DRV:/usr/local/lib/libnvidia-nvvm.so:ro -v $L/libnvidia-ml.so.$DRV:/usr/local/lib/libnvidia-ml.so.1:ro"
MNT="-v ${FLAMBE_SCRATCH}/flambe_yards:${FLAMBE_SCRATCH}/flambe_yards:ro -v $T:/workspace/terra:ro -v $T/SousVide_official:/workspace/SousVide_official:ro
 -v $T/src_ng/svnet.py:/workspace/SousVide_official/src/sousvide/control/networks/svnet.py:ro -v $T/FiGS-Standalone:/workspace/FiGS-Standalone:ro
 -v $T/data_utils_patched.py:/usr/local/lib/python3.10/dist-packages/nerfstudio/data/utils/data_utils.py:ro -v $R/synth_yards:/workspace/synth_yards:ro
 -v $G:/g2:ro -v $NYR:$NYR:ro -v $DS:/s/f88_render.py:ro -v $DA:/s/f88_a2.py:ro -v $O:/o -v $T/.hf_cache:/hfcache:ro -w /workspace/terra/flambe_eval -e HOME=/tmp -e HF_HOME=/hfcache -e HF_HUB_OFFLINE=1
 -e PYTHONPATH=/workspace/terra/flambe_eval:/workspace/SousVide_official/src:/workspace/FiGS-Standalone/src -e SY_ROOT=/workspace/synth_yards"   # v2: score.SY inside the container, as F88
log "start: S4SB sheets v1 (10 landings + 20 sampled A2) on smi $CARD, dirs '$DIRS', expected $NEXP sheets, render $(md5sum < $DS | cut -c1-8), out $O"
t0=$(date +%s)
while :; do
  until [ "$(awk '{print int($1)}' /proc/loadavg)" -lt 100 ]; do sleep 60; done; cpu_budget_wait 4 $LOG $CN
  FREE=$(nvidia-smi -i $CARD --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9); [ -n "$FREE" ] && [ "$FREE" -ge 10240 ] || die "smi $CARD free ${FREE:-?} MiB < 10240 MiB at launch"   # t16 frames
  out=$(gpuN_launch $CN 8192 0 docker run -d --rm --name $CN --cpus 4 --memory 48g --shm-size=8g --user $(id -u):$(id -g) $GPU $MNT figs-sv:latest \
        bash -c "ldconfig /usr/local/lib 2>/dev/null; { $CMD; } >> /o/render.log 2>&1" 2>>$LOG); rc=$?
  if [ $rc = 0 ]; then log "$CN launched: $out"; notify "Worker GPU launch: new-yard landing frames $CN on smi $CARD (--cpus 4); $out"; sleep 60; r=$(labon); [ -n "${r// /}" ] && { docker stop $CN > /dev/null 2>&1; die "lab on card $CARD 3 min after launch: $r (ours stopped)"; }; break; fi
  [ $rc = 2 ] && echo "$out" | grep -q "container gone" && grep -q F88_RENDER_DONE $O/render.log 2>/dev/null && { log "$CN finished before the 2-min check (F88_RENDER_DONE line present)"; break; }
  [ $rc = 2 ] && die "$CN stopped at the 2-min check ($out)"
  echo "$out" | grep -q "launch command failed" && die "$CN launch command failed"
  [ $(( $(date +%s) - t0 )) -ge 21600 ] && die "$CN not launched within 6 h ($out)"; log "wait (no room): $out"; sleep 600
done
while docker ps --format '{{.Names}}' | grep -qx $CN; do   # t16 frames: stop if smi $CARD used memory passes 44 GB (the training may grow)
  U=$(nvidia-smi -i $CARD --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9); [ -n "$U" ] && [ "$U" -gt 45056 ] && { docker stop $CN > /dev/null 2>&1; die "smi $CARD used $U MiB > 45056 MiB (44 GB): frames container stopped"; }; sleep 30; done
ND=$(grep -c F88_RENDER_DONE $O/render.log 2>/dev/null); NA=$(grep -c F88_A2_DONE $O/render.log 2>/dev/null); NP=$(ls $O/*/*.png 2>/dev/null | wc -l)   # s4sb sheets
[ "$ND" = "$(echo $DIRS | wc -w)" ] || die "F88_RENDER_DONE lines ${ND:-0}, expected $(echo $DIRS | wc -w)"; [ "$NA" = "$(echo $A2IDS | wc -w)" ] || die "F88_A2_DONE lines ${NA:-0}, expected $(echo $A2IDS | wc -w)"; [ "$NP" = "$NEXP" ] || die "sheets $NP, expected $NEXP"   # s4sb sheets
log "S4SB_SHEETS_DONE $NP sheets (expected $NEXP: $NL landings + $((NEXP - NL)) A2)"
notify "Worker S4SB sheets: S4SB_SHEETS_DONE $NP sheets ($NL landings + $((NEXP - NL)) sampled A2) in gate2/newyard_score/$OT/"
