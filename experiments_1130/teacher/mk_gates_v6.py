# F271 gates v6 (Lead 02:53 (3), Reviewer 1: G2 FAILs stand, fix the cause as a new file): makes oa_gates_v6.py from oa_gates_v5.py 9b719580 (not changed). usage: python3 mk_gates_v6.py <v5 md5>
# Cause [measured, oa_g2diag_v4.py 60136d0f]: the dynamics integrator is acados IRK (terra/FiGS-Standalone/src/figs/simulator.py l192), whose stage values persist between calls as
#   the next Newton start, so a flight's first step depends on how the PREVIOUS flight in the same process ended (syn_003: g345 then g347 -> X differs at step 1 with every
#   command equal; g347 alone, or with the prime below, is equal up to the moved door's first sighting k1 5456). Not a door field in the controller (prev_oz 0 at reset in both).
# Change only: before EVERY fly_one in flyall (baseline, W0, W1, once), one integrator step from a fixed hover state XP with U0 -> U0, so each flight starts from the same
#   IRK warm start whatever flew before. Everything else = v5 (W0 tracks kept, G2 per Amendment 3, G3 to g3_<yard>.json only).
import hashlib, sys
N = __import__('os').environ.get('FLAMBE_ROOT', '/path/to/flambe') + '/research/01_docs/think_1129/f271_1129/'
src = open(N + 'oa_gates_v5.py').read(); assert hashlib.md5(src.encode()).hexdigest() == sys.argv[1], 'v5 md5 changed'
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:80], s.count(a)); return s.replace(a, b)
s = src
s = rep(s, '"""v5 (F278,', '"""v6 (Lead 02:53 / Reviewer 1; made by mk_gates_v6.py from oa_gates_v5.py 9b719580): one fixed integrator step (hover state XP, U0 -> U0) before every flight, so the\nacados IRK warm start no longer carries over from the previous flight (the G2 step-1 failures on syn_003 / 005 / 010). Nothing else changed. v5 docstring:\nv5 (F278,')
s = rep(s, 'SAVEW = None   # v5\n', 'SAVEW = None   # v5\nimport obs_relabel_z as _OZ; XP = np.r_[0.0, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]   # v6: fixed prime state\n')
s = rep(s, "        n0 = len(oa.stats().get(\"first_seen_k\", [])); oa.pop_known(); t0 = time.time(); r = ge.fly_one(dict(m)); w = time.time() - t0\n",
        "        _OZ.DYN.step(XP, ge.U0, ge.U0)   # v6: deterministic IRK warm start before every flight\n"
        "        n0 = len(oa.stats().get(\"first_seen_k\", [])); oa.pop_known(); t0 = time.time(); r = ge.fly_one(dict(m)); w = time.time() - t0\n")
f = N + 'oa_gates_v6.py'; open(f, 'w').write(s); print('wrote', f, hashlib.md5(s.encode()).hexdigest())
