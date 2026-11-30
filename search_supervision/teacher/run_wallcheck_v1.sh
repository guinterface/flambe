#!/bin/bash
# F271 G2 moved-door plannability pre-check (oa_wallcheck_v1.py) on all 41 stream yards (the 8 already in g41v6 included as a consistency check). Mounts as run_regen_test_v1.sh.
# CPU only, 2 CPUs (one spawned process at a time), container f59_oawall. usage: [DRY=1] bash run_wallcheck_v1.sh   (DRY: yard list + imports, no /out mount)
R=${FLAMBE_ROOT}; T=$R/terra; N=$R/research/01_docs/think_1129/f271_1129; O=${FLAMBE_SCRATCH}/flambe_cache/f271_regen/wallcheck_v1
YS=$(ls ${FLAMBE_SCRATCH}/flambe_cache/f100_hist_dt10_v1/stream); [ "$(echo $YS | wc -w)" = 41 ] || { echo "refused: not 41 stream yards"; exit 1; }
A=""; for y in $YS; do case $y in syn_034|syn_035|syn_036|syn_037) A="$A $y:${y}_v4";; *) A="$A $y";; esac; done
MNT="-v ${FLAMBE_SCRATCH}/flambe_yards:${FLAMBE_SCRATCH}/flambe_yards:ro -v $T:/workspace/terra:ro -v $T/SousVide_official/src:/workspace/SousVide_official/src:ro -v $T/src_ng/svnet.py:/workspace/SousVide_official/src/sousvide/control/networks/svnet.py:ro -v $T/FiGS-Standalone:/workspace/FiGS-Standalone:ro -v $T/data_utils_patched.py:/usr/local/lib/python3.10/dist-packages/nerfstudio/data/utils/data_utils.py:ro -v $R/synth_yards:/workspace/synth_yards:ro -v $R/synth_yards/yards:/yd:ro -v $R/research/02_experiments/gate2:/g2:ro -v $R/research/01_docs/f119_1122/lead_g2_dagger_78v13o.py:/s/lead_g2_dagger.py:ro -v $R/research/01_docs/think_1128/f245_1128:/fz:ro -v $N:/n:ro"
ENV="-e DEV=cpu -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=1 -w /workspace/terra/flambe_eval -e HOME=/tmp -e PYTHONPATH=/workspace/terra/flambe_eval:/workspace/SousVide_official/src:/workspace/FiGS-Standalone/src"
if [ "${DRY:-0}" = 1 ]; then
  docker run --rm --name f59_oawall_dry --cpus 1 --user $(id -u):$(id -g) $MNT $ENV figs-sv:latest python3 -c "
import sys, os; sys.path.insert(0, '/n'); import oa_wallcheck_v1, oa_regen_v1
A = '$A'.split(); miss = [a for a in A if not os.path.exists('/g2/' + (a.split(':') + [a])[1] + '/starts.json')]
print('DRY: wallcheck imports ok;', len(A), 'yards; starts.json missing:', miss)"
  exit $?
fi
mkdir -p $O; . $R/run/flambe_cpu_budget_v2.sh; cpu_budget_wait 2 $N/budget.log f59_oawall > /dev/null
docker run --rm --name f59_oawall --cpus 2 --memory 16g --user $(id -u):$(id -g) $MNT -v $O:/out $ENV figs-sv:latest python3 /n/oa_wallcheck_v1.py /out/wallcheck.json $A > $O/wallcheck.log 2>&1; echo "rc $?" >> $O/wallcheck.log
grep -q "^OA_WALLCHECK_DONE yards 41 " $O/wallcheck.log || { echo "post-run: no 'OA_WALLCHECK_DONE yards 41' line" >> $O/wallcheck.log; exit 1; }
