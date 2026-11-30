#!/bin/bash
# F271 gates runner v4 (oa_gates_v6.py, Amendment 3 590e9ecb; copy of run_gates_v3.sh 2fecd229 + YARD_DIRS passed): one container per yard, CPU only. usage: [YARD_DIRS=..] bash run_gates_v4.sh <yard> <tag> [OA_N]
R=${FLAMBE_ROOT}; T=$R/terra; N=$R/research/01_docs/think_1129/f271_1129; Y=$1; TAG=$2; ON=${3:-}; NR=${4:-10}; O=${FLAMBE_SCRATCH}/flambe_cache/f271_gates/$TAG/$Y; mkdir -p $O/tracks
. $R/run/flambe_cpu_budget_v2.sh; cpu_budget_wait 2 $N/budget.log f59_oa_${TAG}_$Y > /dev/null
docker run --rm --name f59_oa_${TAG}_$Y --cpus 2 --memory 16g --user $(id -u):$(id -g) -e DEV=cpu -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=1 -e OA_MAX_S=${OA_MAX_S:-300} ${YARD_DIRS:+-e YARD_DIRS=$YARD_DIRS} ${ON:+-e OA_N=$ON} \
 -v ${FLAMBE_SCRATCH}/flambe_yards:${FLAMBE_SCRATCH}/flambe_yards:ro -v $T:/workspace/terra:ro -v $T/SousVide_official/src:/workspace/SousVide_official/src:ro \
 -v $T/src_ng/svnet.py:/workspace/SousVide_official/src/sousvide/control/networks/svnet.py:ro -v $T/FiGS-Standalone:/workspace/FiGS-Standalone:ro \
 -v $T/data_utils_patched.py:/usr/local/lib/python3.10/dist-packages/nerfstudio/data/utils/data_utils.py:ro -v $R/synth_yards:/workspace/synth_yards:ro -v $R/synth_yards/yards:/yd:ro \
 -v $R/research/02_experiments/gate2:/g2:ro -v $R/research/01_docs/f119_1122/lead_g2_dagger_78v13o.py:/s/lead_g2_dagger.py:ro -v $R/research/01_docs/think_1128/f245_1128:/fz:ro \
 -v $N:/n:ro -v $O:/out -w /workspace/terra/flambe_eval -e HOME=/tmp -e PYTHONPATH=/workspace/terra/flambe_eval:/workspace/SousVide_official/src:/workspace/FiGS-Standalone/src \
 figs-sv:latest python3 /n/oa_gates_v6.py $Y /out/gates_$Y.json $NR > $O/gates.log 2>&1; echo "rc $?" >> $O/gates.log
