#!/bin/bash
# v2 (Lead 08:23 (a3)): made by mk_regen_data_v2.py from run_regen_data_v1.sh; optional YARD arg = one piece; oa_regen_v2.py (recover resumes). v1 header follows.
# F278 (b) data: relabel_oa then recover_oa (oa_regen_v2.py, mode window, OA_MAX_S 300 for recovery) on one round-1 student run. CPU only, 8 CPUs, NP 8, container f59_oadat_<tag>_<rel|rec>.
# Mounts as run_regen_test_v1.sh; out ${FLAMBE_DATA}/flambe_oa3/regen_v1 (dag_oa_<tag>.npz/.json, rec_oa_<tag>.npz/.json, parts dirs). Resumes from the parts cache.
# usage: [DRY=1] bash run_regen_data_v1.sh r78r1s0|f82n16s0   (DRY: imports + flight counts, no /out mount)
R=${FLAMBE_ROOT}; T=$R/terra; N=$R/research/01_docs/think_1129/f271_1129; TAG=$1; PY=${2:-}; O=${FLAMBE_DATA}/flambe_oa3/regen_v1; G=$R/research/02_experiments/gate2
case $TAG in r78r1s0) TD=/g2/r78/round1/s0/fly/tracks_s0; HTD=$G/r78/round1/s0/fly/tracks_s0;; f82n16s0) TD=/g2/f82/n16_v1/s0/fly/tracks_s0; HTD=$G/f82/n16_v1/s0/fly/tracks_s0;; *) echo "refused: tag r78r1s0|f82n16s0"; exit 1;; esac
YS=$(ls $HTD | paste -sd,); [ -z "$PY" ] || { echo ",$YS," | grep -q ",$PY," || { echo "refused: $PY not in $TAG"; exit 1; }; YS=$PY; }; SX=${PY:+_$PY}; [ -n "$YS" ] || { echo "refused: no yards in $HTD"; exit 1; }
MNT="-v ${FLAMBE_SCRATCH}/flambe_yards:${FLAMBE_SCRATCH}/flambe_yards:ro -v $T:/workspace/terra:ro -v $T/SousVide_official/src:/workspace/SousVide_official/src:ro -v $T/src_ng/svnet.py:/workspace/SousVide_official/src/sousvide/control/networks/svnet.py:ro -v $T/FiGS-Standalone:/workspace/FiGS-Standalone:ro -v $T/data_utils_patched.py:/usr/local/lib/python3.10/dist-packages/nerfstudio/data/utils/data_utils.py:ro -v $R/synth_yards:/workspace/synth_yards:ro -v $R/synth_yards/yards:/yd:ro -v $G:/g2:ro -v $R/research/01_docs/f119_1122/lead_g2_dagger_78v13o.py:/s/lead_g2_dagger.py:ro -v $R/research/01_docs/think_1128/f245_1128:/fz:ro -v $N:/n:ro"
ENV="-e DEV=cpu -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=1 -e YARDS=$YS -e OA_MAX_S=300 -w /workspace/terra/flambe_eval -e HOME=/tmp -e PYTHONPATH=/workspace/terra/flambe_eval:/workspace/SousVide_official/src:/workspace/FiGS-Standalone/src"
if [ "${DRY:-0}" = 1 ]; then
  docker run --rm --name f59_oadat_dry_$TAG --cpus 1 --user $(id -u):$(id -g) $MNT $ENV figs-sv:latest python3 -c "
import sys, os, json; sys.path.insert(0, '/n'); import oa_regen_v2 as r; r.winit('${YS%%,*}', mem=None)
Y = r._yards(); fl = {y: sum(os.path.exists(f'$TD/{y}/{s[\"id\"]}.json') for s in r._starts(y)) for y in Y}
tk = {y: sum(1 for s in r._starts(y) if os.path.exists(f'$TD/{y}/{s[\"id\"]}.json') and json.load(open(f'$TD/{y}/{s[\"id\"]}.json')).get('outcome') == 'takeover') for y in Y}
print('DRY: oa_regen_v2 data $TAG: yards', len(Y), 'flown flights', sum(fl.values()), 'takeovers', sum(tk.values()), '; out $O (not mounted in DRY); OA_MAX_S 300; NP 8')"
  exit $?
fi
mkdir -p $O; . $R/run/flambe_cpu_budget_v2.sh
for md in relabel recover; do
  C=f59_oadat_${TAG}${SX}_${md:0:3}; cpu_budget_wait 8 $N/budget.log $C > /dev/null
  docker run --rm --name $C --cpus 8 --memory 48g --user $(id -u):$(id -g) $MNT -v $O:/out $ENV figs-sv:latest python3 /n/oa_regen_v2.py $md $TD /out $TAG 8 > $O/${md}_$TAG$SX.log 2>&1; echo "rc $?" >> $O/${md}_$TAG$SX.log
done
grep -q "^OA_RELABEL_DONE " $O/relabel_$TAG$SX.log || { echo "post-run: no OA_RELABEL_DONE line" >> $O/relabel_$TAG$SX.log; exit 1; }
grep -q "^OA_RECOVER_DONE " $O/recover_$TAG$SX.log || { echo "post-run: no OA_RECOVER_DONE line" >> $O/recover_$TAG$SX.log; exit 1; }
