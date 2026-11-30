"""Generator: run/chain_v3_mon_v26o6e.sh from run/chain_v3_mon_v26o6d.sh 59b47f7a (not changed). Lead 09:40 (b): a step counts as done (skipped) if its state is 'done' in chain_v4p (PCD)
OR in chain_v4o (PPCD, new variable on its own line), or its done line is already in its log (as before). skipd's test moves into skipwhy() (no side effects), so the DRY can list the
SKIPPED set; skipd's side effects (state done, skipped_<step> marker, SKIPPED line) are unchanged. Nothing else."""
import hashlib
R = __import__("os").environ.get("FLAMBE_ROOT", "/path/to/flambe") + "/run"; src = open(f"{R}/chain_v3_mon_v26o6d.sh").read(); assert hashlib.md5(src.encode()).hexdigest()[:8] == "59b47f7a", "v26o6d md5"
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:90], s.count(a)); return s.replace(a, b)
s = src
cfg = [l for l in s.split("\n") if l.startswith("R=${FLAMBE_ROOT}; G=$R/research/02_experiments/gate2; CD=$G/chain_v4q;")]; assert len(cfg) == 1
s = rep(s, cfg[0] + "\n", cfg[0] + "\n" + "PPCD=${CHAIN_PREV2_CD:-$G/chain_v4o}   # v26o6e: the chain before PCD; its done states also count as done\n")
old = 'skipd() { local s=$1 d; if [ "$(cat $PCD/state_$s 2>/dev/null)" = done ]; then d="done in the previous chain ($PCD/state_$s)"; else d=$(dlog $s); [ -n "$d" ] && grep -q "${d#*|}" "${d%%|*}" 2>/dev/null || return 1; d="done line already in ${d%%|*}"; fi\n'
new = ('skipwhy() { local s=$1 d; if [ "$(cat $PCD/state_$s 2>/dev/null)" = done ]; then echo "done in the previous chain ($PCD/state_$s)"; elif [ "$(cat $PPCD/state_$s 2>/dev/null)" = done ]; then echo "done in the chain before ($PPCD/state_$s)"; else d=$(dlog $s); [ -n "$d" ] && grep -q "${d#*|}" "${d%%|*}" 2>/dev/null || return 1; echo "done line already in ${d%%|*}"; fi; }   # v26o6e: the test only, no side effects\n'
       'skipd() { local s=$1 d; d=$(skipwhy $s) || return 1\n')
s = rep(s, old, new)
g = '  say "DRY: config (v26o6c l50-60):'; assert s.count(g) == 1
i = s.index("\n", s.index(g)) + 1
s = s[:i] + '  say "DRY: SKIPPED set (state done in $PCD or $PPCD, or done line in its log): $(for s in $STEPS; do skipwhy $s > /dev/null && printf \'%s \' $s; done)"   # v26o6e\n' + s[i:]
hdr = "# v26o6e (Lead 09:40 (b)): made by mk_chain_v26o_v12.py from chain_v3_mon_v26o6d.sh 59b47f7a; a step is skipped if done in chain_v4p OR chain_v4o (PPCD); the DRY lists the SKIPPED set.\n"
sb = "#!/usr/bin/env bash\n"; assert s.startswith(sb); s = s.replace(sb, sb + hdr, 1)
open(f"{R}/chain_v3_mon_v26o6e.sh", "w").write(s); print("wrote", hashlib.md5(s.encode()).hexdigest())
