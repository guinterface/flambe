#!/usr/bin/env bash
# s4scm v2 (Lead 11-30 08:14, C175: S4sM s1 before trS42): new file from run/lead_lineh_s4s_anycard_v4.sh df8ba02b (not changed), made by
#   research/01_docs/think_1129/f273_1129/mk_lineh_s4scm_v2.py = the s4scm v1 d97bd0b3 changes (mk_lineh_s4scm_v1.py) on s4s v4, which has SEED=0|1|2. Trainer
#   lead_g2_dagger_78v13o_s4scm_v1.py d3eb3204; flags ${FLAMBE_SCRATCH}/flambe_cache/f273_s4sm_flags_v2 (manifest a9290bb4) at /cm, CONCEPT_MASK=/cm; 'v13o_s4scm CONCEPT_MASK' line required;
#   out gate2/lineh/s4scm_<recipe>_<mode>_s<k> (SMOKE2: _smoke2); containers lh_s4scm<k>_* (k 0: lh_s4scm_*). S4sM s1 = SEED=1. s4s v4 header follows.
# s4s v4 (Reviewer 1 via Lead 17:2x): = s4s v3 5430b36d with the after-train line fixed (v3 commented out v2 l158's required-line loop). New file from run/lead_lineh_s4s_anycard_v2.sh 9a12c6f7 (not
#   changed), made by research/01_docs/think_1129/f274_1129/mk_lineh_s4s_v4.py. s4s v3 notes follow.
# s4s v3 (Lead 11-29 14:4x F274 prerequisite): new file from run/lead_lineh_s4s_anycard_v2.sh 9a12c6f7 (not changed), made by research/01_docs/think_1129/f274_1129/mk_lineh_s4s_v3.py.
#   Changes only: SEED=0|1|2 (default 0 = v2) on the Line H seed-k rule: train seed arg k; base g2base_student_s0_ep08.pt (k 0) or g2base_student_s1_ep08.pt 22894ac6 (k 1, 2);
#   BASE_SEED_OK=1 + its line required for k 2; SEED=k in the check; ckpt student_s<k>_dag.pt; out s4s_<recipe>_<mode>_s<k>; containers lh_s4s<k>_* for k 1, 2.
#   usage: CARD=<0|1> RECIPE=<...> [SEED=0|1|2] [S4S_MODE=los|v4] [S4S_STATS=...] [SMOKE2=1] [DRY=1] bash run/lead_lineh_s4s_anycard_v4.sh. s4s v2 header follows.
# s4s v2 (worker 11-29 08:2x, for chain v26n3): new file from run/lead_lineh_s4s_anycard_v1.sh f65af6de (not changed), made by research/01_docs/think_1129/v26n3_1129/mk_lineh_s4s_v2.py.
#   ONE change: the after-train h13 'state_yaw' key test runs only for recipes with STATE_YAW (HDG, BODYH); v1 ran it for every recipe, so RECIPE=LH|BODY died after train
#   (the trainer writes the key only with STATE_YAW, v13o_s4s v2 l405) before the 'ckpt md5 after train' line. v1 header follows.
# s4s v1 (Lead 11-29 00:3x F254 follow-up, Direction C133 / 00:22 / 00:33): new file from lead_lineh_hdg_anycard_v1b.sh dfba7bf6 (not changed), made by
#   research/01_docs/think_1129/f254_1129/mk_lineh_s4s_v1.py; extends lead_lineh_hdgs4s_anycard_v1.sh baa77e28 (Reviewer 1 code OK) with two switches:
#   RECIPE=HDG|LH|BODY|BODYH (required): train line and required switches line of the OK'd launcher of that recipe (HDG = hdg v1b, STATE_YAW=1 world;
#   LH = Line H s0, world, no STATE_YAW; BODY = body anycard v1 aee07c84, XY_FRAME=body; BODYH = bodyh v2 37326a96, STATE_YAW=1 XY_FRAME=body);
#   S4S_STATS=recompute|base (default recompute, Direction 00:33; under XY_FRAME=body the trainer recomputes all statistics anyway). S4S_MODE=los|v4 (default los).
#   Trainer lead_g2_dagger_78v13o_s4s_v2.py. Stream yaw column from the F253 override (manifest 5a2481f5, every file checked); DAgger / recovery from F252's
#   s4_<mode> files. BIND-MOUNT FINDING (F254 test 4): the S4 DAG files work ONLY bind-mounted over the 4 stored DAG paths: the h13 pools read <name>.json and
#   tracks_s0 beside each DAG file and the HIST cache keys recovery rows by the path under gate2 (a run with the S4 files at their own paths failed in the
#   DataLoader). DRY checks the 4 mount targets = the DAG spec, and json + tracks_s0 beside each. Out gate2/lineh/s4s_<recipe>_<mode>_s0 (SMOKE2=1: _smoke2).
# HEADING-GIVEN v1 (Lead 11-27 16:xx, Direction C117 (2); bar score/HEADING_GIVEN_BAR.md d6873373): new file from run/lead_lineh_body_anycard_v1.sh aee07c84
#   (not changed). The world-frame (Line H s0) recipe given its absolute heading. Changes only: (1) trainer v13o 64f4cbb9 (Reviewer 1 OK 15:31) instead of
#   v13n; (2) XY_FRAME=body removed from the train line (world frame = Line H s0's switches line S0SW is the required line) and STATE_YAW=1 added:
#   YAW ENCODING = cos(yaw), sin(yaw) of the true sim yaw (h13_yaw, the same function XY_FRAME=body uses) appended to STATE_IN (4 -> 6), at label time
#   from the sample state and at execution from the current state; (3) the early and after-train checks also require the 'v13o STATE_YAW' line and the
#   'h13 state_yaw' key in the saved ckpt; (4) out gate2/lineh/hdg_s0 (SMOKE2=1: hdg_s0_smoke2: early lines, first loss line, stop; done line
#   HDG_SMOKE2_DONE PASS); containers ${CN}_main / ${CN}_check; log tags. Seed 0, round-0 s0 base 7e81282e, same 4 DAG files, data, cache, AUG, steps,
#   save cadence as BODY s0 (RESUME_EVERY 2500, CKPT_EVERY_STEPS 10000; Line H s0 itself had no resume saves: save cadence only).
#   usage: CARD=<0|1> [DRY=1] [SMOKE2=1] bash run/lead_lineh_hdg_anycard_v1.sh
# ANY-CARD copy v1 (Lead 11-24, F142, C52/C58): made by mk_anycard_v1.py from the source named below (source not changed). Only card handling changes: CARD=<smi index> picks the device; guards count this card only; train containers lh_<tag>_main / lh_<tag>_check. Source: run/lead_lineh_body_v3.sh.
case "${CARD:-}" in 0) DEV=/dev/nvidia2;; 1) DEV=/dev/nvidia3;; 2) DEV=/dev/nvidia0;; 3) DEV=/dev/nvidia1;; *) echo "refused: CARD=<smi index 0-3> required (any-card launcher, C52/C58)"; exit 1;; esac   # FLAMBE_CARDMAP
if grep -v FLAMBE_CARDMAP "$0" | grep -qE '/dev/nvidia[0-9]'; then echo "refused: a literal /dev/nvidiaN outside the card map lines"; exit 1; fi   # FLAMBE_CARDMAP
ctrs_on_dev() { for c in $(docker ps --format '{{.Names}}'); do docker inspect -f '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' $c 2>/dev/null | grep -qw "$DEV" && echo $c; done; }   # FLAMBE_CARDMAP
same_card_pids() { while read p _; do [ "$(awk '/^PPid/ {print $2}' /proc/$p/status 2>/dev/null)" = "$$" ] && continue; c=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CARD=//p'); [ "${c:-0}" = "$CARD" ] && echo $p; done; }   # skips this script's own pipeline subshells (same argv)   # FLAMBE_CARDMAP
# Line H body-frame (drone-relative, C16) train v3 (Lead 11-23 10:4x, Direction 08:06: every training saves at 10k and 20k). New file from
#   lead_lineh_body_v2.sh eb89cc9a (not changed). ONE change: CKPT_EVERY_STEPS 30000 -> 10000 in the train line (step checkpoints _step10000 / _step20000,
#   ~95 MB each; RESUME_EVERY 2500 kept for save-and-stop). v2 header follows.
# Line H BODY-FRAME train v2 (Lead 11-22 21:03 item 4; Direction allows; C20 item 6: may follow C13 on Monday in lab hours, started by hand). New file from
#   run/lead_lineh_body_v1.sh 693ad8bb (not changed). Changes only: (1) trainer research/01_docs/f119_1122/lead_g2_dagger_78v13n.py 70e848f7 (v13j + resume
#   options + GRID_ONLY + BASE_SEED_OK, all unset = v13j byte for byte except as set; off-identity shown: v13l/v13m tests 15:46-16:28, v13n test 19:22)
#   instead of v13j efe12c84; (2) RESUME_SAVE=1 RESUME_EVERY=2500 in the train line (one resume file, overwritten every 2500 steps; a STOP_NOW file in
#   gate2/lineh/body_s0/s0/main stops at the next step with a resume file; a resume = a new launcher with RESUME_FROM, not built); (3) the early check (within
#   5 min) and the after-train check also require 'v13l RESUME_SAVE every 2500 steps'; the switches line is still checked against body_v1's intended line
#   (s0's with XY_FRAME=body, BSW below). Same out dir gate2/lineh/body_s0 (absent; body_v1 never ran), so the accepted body stepped launcher
#   run/lead_stepped2_body_v1.sh 5bfd2d89 pins from its smoke.log unchanged. Card: smi $CARD = $DEV. One training: C23 reading rule applies.
#   usage: [DRY=1] setsid nohup bash run/lead_lineh_body_v2.sh
# Line H BODY-FRAME train v1 (Lead 11-22 12:59 Direction C16 item E; 14:41 mechanism). New file from run/lead_lineh_train_v1.sh f1c05853 (not changed).
#   Changes only: (1) XY_FRAME=body (the ONE recipe change); (2) LH_EXTRA fixed in the train line to Line H s0's value 'CONCEPT_JOINT=1 STATE_IN=1' (from
#   gate2/lineh/train_v1/smoke.log 04:36:18), env LH_EXTRA / LH_STEPS refused, STEPS 30000; (3) out dir gate2/lineh/body_s0 (own smoke.log); (4) DRY prints
#   the reference run's (Line H s0) start line and switches line next to this run's train line and required switches line; (5) EARLY check: within 5 min of
#   the launch the train log's 'v13h switches' line must equal Line H s0's with XY_FRAME=body, else the container is stopped and the run FAIL_STOPs; the
#   same check again after train. Seed 0, same data / cache / AUG / round-0 s0 ckpt as s0. NOT RUN without the Lead's diff read + Reviewer 1's GPU check.
#   usage: [DRY=1] setsid nohup bash run/lead_lineh_body_v1.sh
# Line H smoke v1 (Lead 11-22 01:08 item 5: short GPU train to an h13 checkpoint + 2-flight check-mode smoke, before the bar and the full train). New file,
#   built from run/lead_f92_combo_v1.sh 964a762d (same GPU / guard / gpu_start lines). NOT RUN without the Lead's diff read + Reviewer 1's GPU check.
# 1. GPU ${CN}_main (need 28672 big 0, --cpus 16): research/01_docs/f100_1122/lead_g2_dagger_78v13j.py efe12c84 train on F92's EXACT recipe and data (F92's train
#    line: AUG + CONCEPT_IN cls_mean + CONCEPT_STATS + 41 stream yards + F82 s0's 4 DAG files) plus HIST=4 HIST_DT=10 HIST_PROJ=128 HIST_CACHE=/c (the grid cache
#    ${FLAMBE_SCRATCH}/flambe_cache/f100_hist_dt10_v1, read-only; must hold its 10074 files) plus LH_EXTRA (default empty; e.g. 'CONCEPT_JOINT=1 STATE_IN=1'),
#    STEPS=LH_STEPS (default 500). FAIL_STOP without: G2_DAGGER_TRAIN_DONE, finite loss, 'AUG on (train only)', 'v13h switches', 'v13j cache check' with min
#    cosine >= 0.99 (the trainer asserts it), 'HIST cache: grid states only'.
# 2. GPU ${CN}_check (need 24576 big 1, --cpus 16): check mode, 2 flights (research/01_docs/f100_1122/lineh_smoke_ids.json: syn_002 g005, g022, copy-check
#    starts), with research/01_docs/score_1121/gate2_multi_kt_gc.py c03c35eb over gate2_multi.py, KEEP_TRACKS=1 LOG_CMD=1; the h13 checkpoint goes through
#    v13j's check_winit_h13 (policy_frame hook, per-flight buffer): FAIL_STOP without R78_CHECK and 2 tracks with GC.
# Guards: md5s (v13j, kt_gc, recipe guard, ids, round-0 s0, 4 DAG files, 8 syn_03x_v4 files); cache file count 10074 and its dump log F100_CACHE_DONE; no FLAMBE
#   GPU launcher / container; fresh out dir gate2/lineh/train_v1; df >= 20. GPU estimate: train 500 steps at ~3.5-3.9 steps/s ~2-3 min + launch, check ~2 min.
# usage: [DRY=1] [LH_STEPS=500] [LH_EXTRA='...'] setsid nohup bash run/lead_lineh_smoke_v1.sh
set -uo pipefail
DRY=${DRY:-0}; k=${SEED:-0}; case $k in 0|1|2) ;; *) echo "refused: SEED=0|1|2"; exit 1;; esac; SFX=$([ $k = 0 ] || echo $k); CN=lh_s4scm$SFX   # s4s v3; s4scm v2: lh_s4scm<k>
BASEF=g2base_student_s0_ep08.pt; BSOK=""; [ $k = 0 ] || BASEF=g2base_student_s1_ep08.pt; [ $k = 2 ] && BSOK="BASE_SEED_OK=1 "; BSO="v13n BASE_SEED_OK: base checkpoint seed 1 != train seed 2"   # s4s v3: Line H seed-k rule
[ -n "${LH_EXTRA+x}" ] || [ -n "${LH_STEPS+x}" ] && { echo "refused: LH_EXTRA / LH_STEPS are fixed in the hdg launcher (s0's recipe + STATE_YAW=1)"; exit 1; }   # hdg
S0SW='v13h switches: CONCEPT_JOINT=1 HIST=4 HIST_PROJ=128 HIST_DT=10 HIST_SRC=cache HIST_CACHE=/c STATE_IN=1 XY_FRAME=world'   # Line H s0's switches line
BSW=$S0SW; case $RECIPE in BODY|BODYH) BSW='v13h switches: CONCEPT_JOINT=1 HIST=4 HIST_PROJ=128 HIST_DT=10 HIST_SRC=cache HIST_CACHE=/c STATE_IN=1 XY_FRAME=body';; esac   # s4s: the recipe's OK'd switches line (world: S0SW; body: body / bodyh launchers')
SYL='v13o STATE_YAW: state input + cos(yaw), sin(yaw) of the true sim yaw'   # hdg: required line
R=${FLAMBE_ROOT}; T=$R/terra; G=$R/research/02_experiments/gate2; S4M=${S4S_MODE:-los}; case $S4M in los|v4) ;; *) echo "refused: S4S_MODE los|v4"; exit 1;; esac; S4ST=${S4S_STATS:-recompute}; case $S4ST in recompute|base) ;; *) echo "refused: S4S_STATS recompute|base"; exit 1;; esac
case ${RECIPE:-} in HDG) RSW="STATE_YAW=1"; SY=1;; LH) RSW=""; SY="";; BODY) RSW="XY_FRAME=body"; SY="";; BODYH) RSW="STATE_YAW=1 XY_FRAME=body"; SY=1;; *) echo "refused: RECIPE=HDG|LH|BODY|BODYH required"; exit 1;; esac   # s4s
RL=$(echo $RECIPE | tr A-Z a-z); W=$G/lineh/s4scm_${RL}_${S4M}_s$k; [ "${SMOKE2:-0}" = 1 ] && W=$G/lineh/s4scm_${RL}_${S4M}_s${k}_smoke2;   # s4s v3: s<k>
 RD=$W/s$k; CA=${FLAMBE_SCRATCH}/flambe_cache/f100_hist_dt10_v1; IDS=$R/research/01_docs/f100_1122/lineh_smoke_ids.json; KGC=$R/research/01_docs/score_1121/gate2_multi_kt_gc.py; L=/usr/lib/x86_64-linux-gnu
D82=$R/research/01_docs/f82_1121; D84=$R/research/01_docs/f84_1121; SC=$R/research/01_docs/think_1129/f273_1129/lead_g2_dagger_78v13o_s4scm_v1.py; RG=$R/run/recipe_guard_v1.sh; KT=$R/research/01_docs/f88_1121/gate2_multi_kt.py   # body v2: v13n
chk() { [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "md5 mismatch: $1"; exit 1; }; }
chk $SC d3eb3204d27d52b73be6aed1d8d97d78; CMH=${FLAMBE_SCRATCH}/flambe_cache/f273_s4sm_flags_v2; CMMM=a9290bb43d7ef47c682e8aadde5c9f98; chk $CMH/cm_manifest.md5 $CMMM;   # s4scm
 chk $RG 37bc77b6a19c6d876ab00615ecca67ee; chk $KGC c03c35ebf4855763e27bcb2712353bca; chk $IDS 9d0285f274d8ca40cea9ae7e3eddaf8b
chk $G/r78/round0/g2base_student_s0_ep08.pt 7e81282e45253d1705af64cb3e1470a0; chk $G/r78/round0/g2base_student_s1_ep08.pt 22894ac688c1880ecbd59493c6890624;   # s4s v3: + the s1 base
 chk $G/r78/round1/s0/fly/dag_s0.npz 45cfab2126581426331c97b8ecf7a491; chk $G/r78/round1/s0/fly/rec_s0.npz ed3e8c03eea575220767d805b2649638
chk $G/f82/n16_v1/s0/fly/dag_s0.npz d78d419d8783024f9940811469a38814; chk $G/f82/n16_v1/s0/fly/rec_s0.npz 941cb8d1b708c4550b7ee5b318f6d2c7
S4D=$R/research/01_docs/think_1128/f253_1128/full_v1; F4=$R/research/01_docs/think_1128/f252_1128/full_v1; S4MM=5a2481f5c0f544b0a89947ffed0ddb9f; chk $S4D/s4s_manifest.md5 $S4MM   # s4s
while read h p; do [ "$(md5sum < $S4D/$(basename $p) | cut -c1-8)" = "$h" ] || { echo "md5 mismatch: $S4D/$(basename $p) (manifest)"; exit 1; }; done < $S4D/s4s_manifest.md5   # s4s: 41 override files
case $S4M in los) chk $F4/r78r1_dag/s4_los_dag_s0.npz 4c94106842ddf090121ba21f5d1ee801; chk $F4/r78r1_rec/s4_los_rec_s0.npz 07841605d6c8cb866bc14ad47a12bcf0; chk $F4/f82n16_dag/s4_los_dag_s0.npz a81f9803dd9dc582b6188df49e14a63b; chk $F4/f82n16_rec/s4_los_rec_s0.npz fb4a2e434992ec71f618f75d7d35065e;;
  v4) chk $F4/r78r1_dag/s4_v4_dag_s0.npz 74e9da373bf675f8e700db1e2b5b0181; chk $F4/r78r1_rec/s4_v4_rec_s0.npz e9913272c843cad4d2072c2bc106328b; chk $F4/f82n16_dag/s4_v4_dag_s0.npz 0abf856d6bb8778522f9d5a7a37d2c15; chk $F4/f82n16_rec/s4_v4_rec_s0.npz 8d90dd4b55e871276ee6feb9799a6659;; esac   # s4s: F252 S4 DAG files
OVT="/g2/r78/round1/s0/fly/dag_s0.npz /g2/r78/round1/s0/fly/rec_s0.npz /g2/f82/n16_v1/s0/fly/dag_s0.npz /g2/f82/n16_v1/s0/fly/rec_s0.npz"   # s4s: bind-mount targets (= the DAG spec)
S4L="v13o_s4s S4S $S4M override: /s4s manifest $S4MM files 41; stats $S4ST"   # s4s: required line (grep -F)
CML="v13o_s4scm CONCEPT_MASK /cm: manifest $CMMM files 10074"   # s4scm: required line (grep -F)
chk $G/syn_034_v4/expert.json a91362d5ab7ca1d95b4b0826dbff6dbb; chk $G/syn_035_v4/expert.json 1e8f7b0f00e5067fdbaaf637a5b8d321; chk $G/syn_036_v4/expert.json 9973a78abeb246e14b6350abbaaff468; chk $G/syn_037_v4/expert.json ff94e9bfc03a3d1529dcbc00ccc5e330
chk $G/syn_034_v4/starts.json 37006d02832f3b5d2ae44af4fc350da8; chk $G/syn_035_v4/starts.json 83081793ad16ec8c2d28ad6834a4c736; chk $G/syn_036_v4/starts.json 75f6a56f8ea1b4a1dd0ec83acf930d4e; chk $G/syn_037_v4/starts.json d79f24b0eee27b7b43a27cc4a4471bd1
grep -q F100_CACHE_DONE $CA/dump.log 2>/dev/null && [ "$(find $CA -name '*.npz' | wc -l)" = 10074 ] || { echo "refused: HIST cache $CA incomplete (no F100_CACHE_DONE or not 10074 files)"; exit 1; }
ps -eo pid=,args= | awk -v me=$$ '$1 != me && $2=="bash" && ($3 ~ /lead_(f79|f8[2-8]|f92)_[a-z0-9_]+\.sh$/ || $3 ~ /lead_(unseen_np8|stepped|stepped2|f100_cache|lineh)_[a-z0-9_]+\.sh$/)' | same_card_pids | grep -q . && { echo "refused: a lead_f79_* / lead_f8x_* / lead_f92_* / lead_unseen_np8_* launcher is running on this card (CARD=$CARD)"; exit 1; }
ctrs_on_dev | grep -qE "^(f75B1u|f79B2|f82|f83|f85|f86|f88|f92|u8_|f100cache|lh_)|st_syn_" && { echo "refused: a FLAMBE GPU-chain container is running on this card ($DEV)"; exit 1; }
[ -e $RD ] && { echo "$RD exists (fresh dir required)"; exit 1; }
[ "$(df --output=avail -BG /project | tail -1 | tr -dc 0-9)" -ge 20 ] || { echo "df /project < 20 GB"; exit 1; }
DAG=/g2/r78/round1/s0/fly/dag_s0.npz,/g2/r78/round1/s0/fly/rec_s0.npz,/g2/f82/n16_v1/s0/fly/dag_s0.npz,/g2/f82/n16_v1/s0/fly/rec_s0.npz
XY="EXTRA_STREAM_YARDS=syn_034,syn_035,syn_036,syn_037 YARD_DIRS=syn_034:syn_034_v4,syn_035:syn_035_v4,syn_036:syn_036_v4,syn_037:syn_037_v4"
TRN="${BSOK}RESUME_SAVE=1 RESUME_EVERY=2500 CKPT_EVERY_STEPS=10000 STREAM_YARDS=ckpt MIX=0.220608 ENC_INIT=dinov2 FREEZE_ENC=1 HEAD_INIT=fresh STEPS=30000 AUG=1 CONCEPT_IN=1 CONCEPT_FEAT=cls_mean CONCEPT_W=0.1 CONCEPT_STATS=1 $XY HIST=4 HIST_DT=10 HIST_PROJ=128 HIST_CACHE=/c CONCEPT_JOINT=1 STATE_IN=1 $RSW S4S_DIR=/s4s S4S_MODE=$S4M S4S_STATS=$S4ST S4S_MANIFEST_MD5=$S4MM CONCEPT_MASK=/cm CONCEPT_MASK_MANIFEST_MD5=$CMMM python3 /s/lead_g2_dagger.py train /g2 $k /g2/r78/round0/$BASEF $DAG /o/main"
CK="SEED=$k KEEP_TRACKS=1"   # s4s v3
CHK="$CK LOG_CMD=1 python3 /s/lead_g2_dagger.py check /g2 /o/main/student_s${k}_dag.pt /a/lineh_smoke_ids.json /o/check 2"
. $RG; RGL=$(recipe_guard "$TRN") || { echo "$RGL"; exit 1; }
if [ "$DRY" = 1 ]; then
  echo "DRY: s4s v3: SEED $k, base $BASEF${BSOK:+ with BASE_SEED_OK=1}, out $W, containers ${CN}_main / ${CN}_check"   # s4s v3
  echo "DRY: s4scm v2: SEED $k: CONCEPT_MASK=/cm ($CMH, manifest ${CMMM:0:8} checked), trainer v13o_s4scm v1 ${SC##*/} (md5 checked), out $W, containers ${CN}_main / ${CN}_check"   # s4scm
  echo "DRY: s4s v1: RECIPE $RECIPE (train switches: STATE_IN=1 ${RSW:-(world, no STATE_YAW)}; required switches line: $BSW; STATE_YAW line $([ -n "$SY" ] && echo required || echo "not required")); S4S_MODE $S4M; S4S_STATS $S4ST; out $W; override $S4D (manifest $S4MM, 41 files checked); required line '$S4L'"
  for p in $OVT; do h=$G${p#/g2}; case ",$DAG," in *",$p,"*) ;; *) echo "DRY: FAIL bind-mount target $p not in the DAG spec"; exit 1;; esac; [ -s ${h%.npz}.json ] && [ -d $(dirname $h)/tracks_s0 ] || { echo "DRY: FAIL $p: no json / tracks_s0 beside it (the h13 pools need them)"; exit 1; }; done
  [ "$(echo $DAG | tr , ' ')" = "$OVT" ] || { echo "DRY: FAIL DAG spec != the 4 bind-mount targets"; exit 1; }
  echo "DRY: bind mounts ok: F252 s4_${S4M} files over the 4 stored DAG paths (= the DAG spec), json + tracks_s0 present beside each"
  echo "DRY: hdg v1: card smi $CARD = $DEV (the only --device); trainer v13o_s4s v2 (recipe $RECIPE); required extra lines 'v13l RESUME_SAVE every 2500 steps'${SY:+ and '$SYL'} and '$S4L' (early 5 min + after train); SMOKE2=${SMOKE2:-0}, out $W"
  echo "DRY: guards passed (md5s v13o / kt_gc / recipe guard / ids / round-0 s0 / 4 DAG files / 8 syn_03x_v4 files; cache complete; no launcher; no container; $RD absent; df >= 20); $RGL"
  echo "DRY: reference start line (Line H s0, gate2/lineh/train_v1/smoke.log): $(grep -m1 'start:' $G/lineh/train_v1/smoke.log | cut -c15-)"   # body
  echo "DRY: reference switches line (Line H s0 train log): $(grep -o -m1 'v13h switches.*' $G/lineh/train_v1/s0/lh_train_main.log)"
  echo "DRY: required switches line for this run (checked within 5 min of launch and after train): $BSW"
  echo "DRY: 1 GPU ${CN}_main need 28672 big 0 --cpus 16 (+ cache -v $CA:/c:ro) : $TRN"
  echo "DRY: 2 GPU ${CN}_check need 24576 big 1 --cpus 16 (+ kt_gc mount) : $CHK"; exit 0; fi
mkdir -p $RD/main
LOG=$W/smoke.log; log() { echo "[lineh train] $(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
notify() { :; }   # internal notifier removed
die() { log "STOP: $*"; notify "Worker Line H S4s $RECIPE $S4M STOPPED: $*"; exit 1; }
[ "$(md5sum < $R/run/gpuN_lock_v1.sh | cut -d" " -f1)" = ab65c48d99114f4f60e6f5fcfba224f8 ] || { echo "refused: gpuN_lock_v1.sh md5"; exit 1; }; GPU_IDX=$CARD; . $R/run/gpuN_lock_v1.sh; [ "$(md5sum < $R/run/flambe_cpu_budget_v2.sh | cut -d" " -f1)" = 946b825841191e7088075e2499a6cf99 ] || { echo "refused: cpu budget v2 md5"; exit 1; }; . $R/run/flambe_cpu_budget_v2.sh
DRV=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/){print $i; exit}}' /proc/driver/nvidia/version)
GPU="--device=$DEV --device=/dev/nvidiactl --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools -e CUDA_VISIBLE_DEVICES=0 -e TORCHDYNAMO_DISABLE=1 -e DEV=cuda -e OMP_NUM_THREADS=3 -e MKL_NUM_THREADS=3 -e TORCH_THREADS=3 -e LD_LIBRARY_PATH=/usr/local/lib:/opt/acados/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
 -v $L/libcuda.so.$DRV:/usr/local/lib/libcuda.so.1:ro -v $L/libcuda.so.$DRV:/usr/local/lib/libcuda.so:ro -v $L/libnvidia-ptxjitcompiler.so.$DRV:/usr/local/lib/libnvidia-ptxjitcompiler.so.1:ro
 -v $L/libnvidia-nvvm.so.$DRV:/usr/local/lib/libnvidia-nvvm.so.4:ro -v $L/libnvidia-nvvm.so.$DRV:/usr/local/lib/libnvidia-nvvm.so:ro -v $L/libnvidia-ml.so.$DRV:/usr/local/lib/libnvidia-ml.so.1:ro"
MNT="-v ${FLAMBE_SCRATCH}/flambe_yards:${FLAMBE_SCRATCH}/flambe_yards:ro -v $T:/workspace/terra:ro -v $T/SousVide_official:/workspace/SousVide_official:ro
 -v $T/src_ng/svnet.py:/workspace/SousVide_official/src/sousvide/control/networks/svnet.py:ro -v $T/FiGS-Standalone:/workspace/FiGS-Standalone:ro
 -v $T/data_utils_patched.py:/usr/local/lib/python3.10/dist-packages/nerfstudio/data/utils/data_utils.py:ro -v $R/synth_yards:/workspace/synth_yards:ro
 -v $G:/g2:ro -v $T/.hf_cache:/hfcache:ro -v $R/research/01_docs/f100_1122:/a:ro -v $RD:/o -v $SC:/s/lead_g2_dagger.py:ro -v $CA:/c:ro -v $S4D:/s4s:ro -v $CMH:/cm:ro -v $F4/r78r1_dag/s4_${S4M}_dag_s0.npz:/g2/r78/round1/s0/fly/dag_s0.npz:ro -v $F4/r78r1_rec/s4_${S4M}_rec_s0.npz:/g2/r78/round1/s0/fly/rec_s0.npz:ro
 -v $F4/f82n16_dag/s4_${S4M}_dag_s0.npz:/g2/f82/n16_v1/s0/fly/dag_s0.npz:ro -v $F4/f82n16_rec/s4_${S4M}_rec_s0.npz:/g2/f82/n16_v1/s0/fly/rec_s0.npz:ro -w /workspace/terra/flambe_eval -e HOME=/tmp -e HF_HOME=/hfcache -e HF_HUB_OFFLINE=1
 -e PYTHONPATH=/workspace/terra/flambe_eval:/workspace/SousVide_official/src:/workspace/FiGS-Standalone/src"
gate() { [ "$(df --output=avail -BG /project | tail -1 | tr -dc 0-9)" -ge 20 ] || die "df /project < 20 GB before $1"; until [ "$(awk '{print int($1)}' /proc/loadavg)" -lt 100 ]; do sleep 60; done; }
gpu_start() {   # name need big cmd [done regex] : returns once launched (or stops)
  local C=$1 need=$2 big=$3 cmd=$4 dn=${5:-}; shift 3; set -- "$cmd"; local t0=$(date +%s)   # v3: optional done regex
  while :; do
    gate $C; cpu_budget_wait 16 $LOG $C
    out=$(gpuN_launch $C $need $big docker run -d --rm --name $C --cpus 16 --memory 96g --shm-size=16g --user $(id -u):$(id -g) $GPU $MNT figs-sv:latest bash -c "ldconfig /usr/local/lib 2>/dev/null; $* > /o/$C.log 2>&1" 2>>$LOG); rc=$?
    [ $rc = 0 ] && { log "$C launched: $out"; notify "Worker GPU launch: Line H smoke $C on smi $CARD (--cpus 16, threads 3); $out"; return 0; }
    [ $rc = 2 ] && [ -n "$dn" ] && echo "$out" | grep -q "container gone" && ! running $C && grep -qE "$dn" $RD/$C.log 2>/dev/null && { log "$C finished before the 2-min check (done line present: $(grep -E "$dn" $RD/$C.log | head -1 | cut -c1-160))"; return 0; }   # v3
    [ $rc = 2 ] && die "$C stopped at the 2-min check ($out)"
    echo "$out" | grep -q "launch command failed" && die "$C launch command failed"
    [ $(( $(date +%s) - t0 )) -ge 21600 ] && die "$C not launched within 6 h ($out)"; log "wait (no room): $out"; sleep 600
  done; }
running() { docker ps --format '{{.Names}}' | grep -qx $1; }
gpu_job() { gpu_start "$@"; while running $1; do sleep 60; done; log "$1 exited"; }
cpu_run() { local C=$1 n=$2; shift 2; gate $C; cpu_budget_wait $n $LOG $C
  docker run --rm --name $C --cpus $n --memory 40g --user $(id -u):$(id -g) -e DEV=cpu -e CUDA_VISIBLE_DEVICES= $MNT figs-sv:latest bash -c "$*" >> $RD/$C.log 2>&1; local rc=$?; log "$C rc $rc"; return $rc; }
ckok() { local P=$RD/main/student_s${k}_dag.pt S M; [ -f $P ] || { log "ckpt missing: $P"; return 1; }; S=$(stat -L -c %s $P)
  [ "$S" -ge 90000000 ] && [ "$S" -le 95000000 ] || { log "ckpt size $S B outside 90-95 MB"; return 1; }; M=$(md5sum < $P | cut -d' ' -f1)
  grep -q "ckpt md5 s0 after train: $M" $LOG || { log "ckpt md5 $M not the one logged after train"; return 1; }; log "ckpt ok: $S B md5 $M"; }
MNT0="$MNT"
log "start: Line H S4s RECIPE=$RECIPE S4S_MODE=$S4M S4S_STATS=$S4ST (s4s v1, trainer v13o_s4s v2); [hdg header:] Line H HEADING-GIVEN s0 v1 (Direction C117 (2), trainer v13o STATE_YAW=1; from body anycard v1 aee07c84) SMOKE2=${SMOKE2:-0}; [body header:] Line H BODY-FRAME train v2 (resume on, v13n; Lead 21:03; from body v1 693ad8bb; Direction C16 E; from train v1 f1c05853; Lead 11-22, from smoke v1 d6dfa2a3; bar f100_1122/LINEH_BAR.md f81777a3), v13n $(md5sum < $SC | cut -c1-8), RESUME_SAVE=1 RESUME_EVERY=2500, STEPS 30000, LH_EXTRA fixed 'CONCEPT_JOINT=1 STATE_IN=1' + XY_FRAME=body (body v1), cache $CA ($(find $CA -name '*.npz' | wc -l) files); $RGL"
gpu_start ${CN}_main 28672 0 "$TRN"; t1=$(date +%s)   # body: early switches check
RSL='v13l RESUME_SAVE every 2500 steps'   # body v2
until grep -q 'v13h switches' $RD/${CN}_main.log 2>/dev/null && grep -q "$RSL" $RD/${CN}_main.log && { [ -z "$SY" ] || grep -q "$SYL" $RD/${CN}_main.log; } && grep -qF "$S4L" $RD/${CN}_main.log; do   # hdg: + STATE_YAW line
  [ $(( $(date +%s) - t1 )) -ge 300 ] && { docker stop ${CN}_main > /dev/null 2>&1; die "early check: no 'v13h switches' + '$RSL'${SY:+ + '$SYL'} + '$S4L' lines within 5 min of launch"; }; sleep 10; done
ESW=$(grep -o -m1 'v13h switches.*' $RD/${CN}_main.log)
[ "$ESW" = "$BSW" ] || { docker stop ${CN}_main > /dev/null 2>&1; die "early check: switches line '$ESW' differs from the required '$BSW' (container stopped)"; }
[ $k = 2 ] && ! grep -qF "$BSO" $RD/${CN}_main.log && { docker stop ${CN}_main > /dev/null 2>&1; die "early check: no '$BSO' line"; }   # s4s v3
grep -qF "$CML" $RD/${CN}_main.log || { docker stop ${CN}_main > /dev/null 2>&1; die "early check: no '$CML' line"; }   # s4scm
log "early switches check ok ($(( $(date +%s) - t1 )) s after launch): $ESW; $(grep -o "v13o STATE_YAW.*" $RD/${CN}_main.log | head -1 | cut -c1-120)"
if [ "${SMOKE2:-0}" = 1 ]; then   # hdg: the 20:00 smoke (C90): early lines checked above, then the first loss line, then stop (out hdg_s0_smoke2)
  until grep -qE "step [0-9]+ loss" $RD/${CN}_main.log 2>/dev/null || ! running ${CN}_main || [ $(( $(date +%s) - t1 )) -ge 600 ]; do sleep 10; done
  running ${CN}_main && docker stop ${CN}_main > /dev/null 2>&1
  grep -q Traceback $RD/${CN}_main.log && die "SMOKE2: Traceback"; for q in ${SY:+"$SYL"} "$RSL" "v13j cache check" "$S4L" "$CML"; do grep -qF "$q" $RD/${CN}_main.log || die "SMOKE2: no '$q' line"; done; grep -qE "step [0-9]+ loss" $RD/${CN}_main.log || die "SMOKE2: no 'step N loss' line"   # v1b (Reviewer 1 C129 20:5x): -F for the literal lines ($SYL has + and (yaw)), -E kept only for the step-loss regex
  log "S4S_SMOKE2_DONE $RECIPE $S4M PASS: $(grep -o 'v13o STATE_YAW.*' $RD/${CN}_main.log | head -1 | cut -c1-100); $(grep -o 'v13h H13 wrapper.*' $RD/${CN}_main.log | head -1 | cut -c1-140); last $(grep -oE 'step [0-9]+ loss [0-9.]+' $RD/${CN}_main.log | tail -1)"; exit 0; fi
while running ${CN}_main; do sleep 60; done; log "${CN}_main exited"
grep -q G2_DAGGER_TRAIN_DONE $RD/${CN}_main.log || die "train: no G2_DAGGER_TRAIN_DONE"
grep -E "step [0-9]+ loss (nan|inf)" $RD/${CN}_main.log | grep -q . && die "train: non-finite loss"
recipe_guard_trainlog $RD/${CN}_main.log "$TRN" > /dev/null || die "train: AUG=1 set but no 'AUG on (train only)' line"
[ "$(grep -o -m1 'v13h switches.*' $RD/${CN}_main.log)" = "$BSW" ] || die "train: v13h switches line differs from the required ($BSW)"   # body
grep -qF "$S4L" $RD/${CN}_main.log || die "train: no '$S4L' line"; grep -qF "$CML" $RD/${CN}_main.log || die "train: no '$CML' line"; [ $k = 2 ] && ! grep -qF "$BSO" $RD/${CN}_main.log && die "train: no '$BSO' line"; for q in ${SY:+"$SYL"} ${SY:+"state 6 (v13o STATE_YAW)"} "$RSL" "v13h switches" "v13j cache check" "HIST cache: grid states only" "v13 CONCEPT_IN" "stream yards 41"; do grep -q "$q" $RD/${CN}_main.log || die "train: no '$q' line"; done
log "$(grep -o 'v13h switches.*' $RD/${CN}_main.log | head -1 | cut -c1-200)"; log "$(grep -o 'v13j cache check.*' $RD/${CN}_main.log | head -1)"; log "$(grep -o 'v13h H13 wrapper.*' $RD/${CN}_main.log | head -1 | cut -c1-200)"
log "$(grep G2_DAGGER_TRAIN_DONE $RD/${CN}_main.log | cut -c1-160); last: $(grep -o 'step [0-9]* loss [0-9.]* [0-9.]* steps/s' $RD/${CN}_main.log | tail -1)"
[ -z "$SY" ] || { SYK=$(python3 -I -c "import zipfile,sys; z=zipfile.ZipFile('$RD/main/student_s${k}_dag.pt'); n=[x for x in z.namelist() if x.endswith('data.pkl')][0]; print(int(b'state_yaw' in z.read(n)))" 2>&1); [ "$SYK" = 1 ] || die "train: ckpt has no state_yaw key in h13 ($SYK)"; }   # hdg   # s4s v2: STATE_YAW recipes only
log "ckpt md5 after train: $(md5sum < $RD/main/student_s${k}_dag.pt | cut -d' ' -f1) ($(stat -c %s $RD/main/student_s${k}_dag.pt) B)"
MNT="$MNT0 -v $KGC:/workspace/terra/flambe_eval/gate2_multi.py:ro"
gpu_job ${CN}_check 24576 1 "$CHK" "R78_CHECK"
grep -q R78_CHECK $RD/${CN}_check.log || die "check: no R78_CHECK"; log "check: $(grep R78_CHECK $RD/${CN}_check.log | cut -c1-200)"
NG=$(python3 -I -c "import zipfile,glob,sys; f=glob.glob('$RD/check/tracks_syn_002/*.npz'); print(len(f), sum('GC.npy' in zipfile.ZipFile(p).namelist() for p in f))")
log "check tracks / with GC: $NG"; [ "$NG" = "2 2" ] || die "check: expected 2 tracks with GC, got '$NG'"
notify "Worker Line H S4s $RECIPE $S4M s0 train done (S4S_TRAIN_DONE $RECIPE $S4M): $(grep -o 'v13j cache check.*' $LOG | tail -1); $(grep 'check: R78_CHECK' $LOG | tail -1 | cut -c30-200); tracks with GC $NG; log gate2/lineh/hdg_s0/smoke.log."
