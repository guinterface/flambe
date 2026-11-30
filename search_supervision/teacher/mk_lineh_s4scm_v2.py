# C175 (Lead 08:14): makes run/lead_lineh_s4scm_anycard_v2.sh = the s4scm v1 changes (mk_lineh_s4scm_v1.py, Reviewer 1 OK'd launcher d97bd0b3) applied to run/lead_lineh_s4s_anycard_v4.sh df8ba02b
# (not changed), which carries SEED=0|1|2 (s4s v3/v4 Line H seed-k rule). So S4sM s1 = SEED=1. Changes vs s4s v4 only: trainer lead_g2_dagger_78v13o_s4scm_v1.py d3eb3204; flags
# f273_s4sm_flags_v2 at /cm (manifest a9290bb4 checked), CONCEPT_MASK=/cm + CONCEPT_MASK_MANIFEST_MD5 in the train line; the 'v13o_s4scm CONCEPT_MASK' line required in the early, SMOKE2
# and after-train checks; out gate2/lineh/s4scm_<recipe>_<mode>_s<k> (_smoke2); containers lh_s4scm<k>_* (k 0: lh_s4scm_*, as v1); one DRY line. usage: python3 mk_lineh_s4scm_v2.py <s4s v4 md5>
import hashlib, sys
R = __import__('os').environ.get('FLAMBE_ROOT', '/path/to/flambe') + '/run/'
src = open(R + 'lead_lineh_s4s_anycard_v4.sh').read(); assert hashlib.md5(src.encode()).hexdigest() == sys.argv[1], 's4s v4 md5 changed'
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:80], s.count(a)); return s.replace(a, b)
TRM = 'd3eb3204d27d52b73be6aed1d8d97d78'; CMH = '${FLAMBE_SCRATCH}/flambe_cache/f273_s4sm_flags_v2'; CMM = 'a9290bb43d7ef47c682e8aadde5c9f98'
s = src
s = rep(s, '#!/usr/bin/env bash\n', '#!/usr/bin/env bash\n'
        '# s4scm v2 (Lead 11-30 08:14, C175: S4sM s1 before trS42): new file from run/lead_lineh_s4s_anycard_v4.sh df8ba02b (not changed), made by\n'
        '#   research/01_docs/think_1129/f273_1129/mk_lineh_s4scm_v2.py = the s4scm v1 d97bd0b3 changes (mk_lineh_s4scm_v1.py) on s4s v4, which has SEED=0|1|2. Trainer\n'
        f'#   lead_g2_dagger_78v13o_s4scm_v1.py d3eb3204; flags {CMH} (manifest {CMM[:8]}) at /cm, CONCEPT_MASK=/cm; \'v13o_s4scm CONCEPT_MASK\' line required;\n'
        '#   out gate2/lineh/s4scm_<recipe>_<mode>_s<k> (SMOKE2: _smoke2); containers lh_s4scm<k>_* (k 0: lh_s4scm_*). S4sM s1 = SEED=1. s4s v4 header follows.\n')
s = rep(s, 'SC=$R/research/01_docs/think_1129/f254_1129/lead_g2_dagger_78v13o_s4s_v2.py;', 'SC=$R/research/01_docs/think_1129/f273_1129/lead_g2_dagger_78v13o_s4scm_v1.py;')
s = rep(s, 'chk $SC 5551ebf84ed354e4c233709f997eda14;', f'chk $SC {TRM}; CMH={CMH}; CMMM={CMM}; chk $CMH/cm_manifest.md5 $CMMM;   # s4scm\n')
s = rep(s, 'W=$G/lineh/s4s_${RL}_${S4M}_s$k; [ "${SMOKE2:-0}" = 1 ] && W=$G/lineh/s4s_${RL}_${S4M}_s${k}_smoke2;', 'W=$G/lineh/s4scm_${RL}_${S4M}_s$k; [ "${SMOKE2:-0}" = 1 ] && W=$G/lineh/s4scm_${RL}_${S4M}_s${k}_smoke2;')
s = rep(s, 'CN=lh_s4s$SFX   # s4s v3', 'CN=lh_s4scm$SFX   # s4s v3; s4scm v2: lh_s4scm<k>')
s = rep(s, 'S4L="v13o_s4s S4S $S4M override: /s4s manifest $S4MM files 41; stats $S4ST"   # s4s: required line (grep -F)\n',
        'S4L="v13o_s4s S4S $S4M override: /s4s manifest $S4MM files 41; stats $S4ST"   # s4s: required line (grep -F)\n'
        'CML="v13o_s4scm CONCEPT_MASK /cm: manifest $CMMM files 10074"   # s4scm: required line (grep -F)\n')
s = rep(s, 'S4S_MANIFEST_MD5=$S4MM python3', 'S4S_MANIFEST_MD5=$S4MM CONCEPT_MASK=/cm CONCEPT_MASK_MANIFEST_MD5=$CMMM python3')
s = rep(s, '-v $S4D:/s4s:ro', '-v $S4D:/s4s:ro -v $CMH:/cm:ro')
s = rep(s, '"v13j cache check" "$S4L"; do grep -qF "$q"', '"v13j cache check" "$S4L" "$CML"; do grep -qF "$q"')
s = rep(s, 'grep -qF "$S4L" $RD/${CN}_main.log || die "train: no \'$S4L\' line";', 'grep -qF "$S4L" $RD/${CN}_main.log || die "train: no \'$S4L\' line"; grep -qF "$CML" $RD/${CN}_main.log || die "train: no \'$CML\' line";')
s = rep(s, 'log "early switches check ok', 'grep -qF "$CML" $RD/${CN}_main.log || { docker stop ${CN}_main > /dev/null 2>&1; die "early check: no \'$CML\' line"; }   # s4scm\nlog "early switches check ok')
s = rep(s, '  echo "DRY: s4s v1: RECIPE $RECIPE', '  echo "DRY: s4scm v2: SEED $k: CONCEPT_MASK=/cm ($CMH, manifest ${CMMM:0:8} checked), trainer v13o_s4scm v1 ${SC##*/} (md5 checked), out $W, containers ${CN}_main / ${CN}_check"   # s4scm\n  echo "DRY: s4s v1: RECIPE $RECIPE')
f = R + 'lead_lineh_s4scm_anycard_v2.sh'; open(f, 'w').write(s); print('wrote', f, hashlib.md5(s.encode()).hexdigest())
