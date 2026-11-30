#!/bin/bash
# F278 (b) tests T0 / T1 / T2 of oa_regen_v1.py on one yard (mounts as run_gates_v6.sh 1ce516c3 + oa_expert_v4). CPU only, 2 CPUs, container f59_oarg_<yard>.
# Runs = the two round-1 student flight sets (r78 round1 s0, f82 n16 s0). usage: [DRY=1] bash run_regen_test_v1.sh <yard> [NREL] [N0]   (DRY: imports + mounts only, no /out mount)
R=${FLAMBE_ROOT}; T=$R/terra; N=$R/research/01_docs/think_1129/f271_1129; Y=$1; NR=${2:-10}; N0=${3:-3}; O=${FLAMBE_SCRATCH}/flambe_cache/f271_regen/test_v1/$Y
TDS=/g2/r78/round1/s0/fly/tracks_s0,/g2/f82/n16_v1/s0/fly/tracks_s0
MNT="-v ${FLAMBE_SCRATCH}/flambe_yards:${FLAMBE_SCRATCH}/flambe_yards:ro -v $T:/workspace/terra:ro -v $T/SousVide_official/src:/workspace/SousVide_official/src:ro -v $T/src_ng/svnet.py:/workspace/SousVide_official/src/sousvide/control/networks/svnet.py:ro -v $T/FiGS-Standalone:/workspace/FiGS-Standalone:ro -v $T/data_utils_patched.py:/usr/local/lib/python3.10/dist-packages/nerfstudio/data/utils/data_utils.py:ro -v $R/synth_yards:/workspace/synth_yards:ro -v $R/synth_yards/yards:/yd:ro -v $R/research/02_experiments/gate2:/g2:ro -v $R/research/01_docs/f119_1122/lead_g2_dagger_78v13o.py:/s/lead_g2_dagger.py:ro -v $R/research/01_docs/think_1128/f245_1128:/fz:ro -v $N:/n:ro"
ENV="-e DEV=cpu -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=1 -e YARDS=$Y -w /workspace/terra/flambe_eval -e HOME=/tmp -e PYTHONPATH=/workspace/terra/flambe_eval:/workspace/SousVide_official/src:/workspace/FiGS-Standalone/src"
if [ "${DRY:-0}" = 1 ]; then
  docker run --rm --name f59_oarg_dry_$Y --cpus 1 --user $(id -u):$(id -g) $MNT $ENV figs-sv:latest python3 -c "
import sys, os; sys.path.insert(0, '/n'); import oa_regen_v1 as r; r.winit('$Y', mem=None); import lead_g2_dagger as lg, oa_expert_v3, oa_expert_v4
S = r._starts('$Y'); td = [t for t in '$TDS'.split(',')]; n = [sum(os.path.exists(f'{t}/$Y/{s[\"id\"]}.json') for s in S) for t in td]
print('DRY: oa_regen_v1 imports ok; $Y train starts', len(S), 'flown per run', n, '; NREL $NR N0 $N0; out $O (not mounted in DRY)')"
  exit $?
fi
mkdir -p $O; . $R/run/flambe_cpu_budget_v2.sh; cpu_budget_wait 2 $N/budget.log f59_oarg_$Y > /dev/null
docker run --rm --name f59_oarg_$Y --cpus 2 --memory 16g --user $(id -u):$(id -g) $MNT -v $O:/out $ENV figs-sv:latest python3 /n/oa_regen_v1.py test $Y $TDS /out/test_$Y.json $NR $N0 > $O/test.log 2>&1; echo "rc $?" >> $O/test.log
grep -q "^OA_REGEN_TEST_DONE $Y" $O/test.log || { echo "post-run: no OA_REGEN_TEST_DONE line" >> $O/test.log; exit 1; }
for q in "^OA_T0 " "^OA_T1 " "^OA_T2 "; do grep -q "$q" $O/test.log || { echo "post-run: no '$q' line" >> $O/test.log; exit 1; }; done
