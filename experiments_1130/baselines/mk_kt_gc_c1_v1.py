"""Generator: gate2_multi_kt_gc_c1.py from research/01_docs/score_1121/gate2_multi_kt_gc.py c03c35eb (not changed). C1_LATCH.md (think_1130): commit-then-descend latch in fly_one,
OFF unless C1_LATCH=1 (unset: every line kt_gc executes is unchanged; the only new lines are guarded by C1)."""
import hashlib
S = __import__("os").environ.get("FLAMBE_ROOT", "/path/to/flambe") + "/research/01_docs/score_1121/gate2_multi_kt_gc.py"; s = open(S).read(); assert hashlib.md5(s.encode()).hexdigest()[:8] == "c03c35eb", "kt_gc md5"
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:90], s.count(a)); return s.replace(a, b)
s = '"""gate2_multi_kt_gc_c1 (C1 latch, think_1130/C1_LATCH.md; made by think_1130/mk_kt_gc_c1_v1.py from score_1121/gate2_multi_kt_gc.py c03c35eb, not changed). C1_LATCH=1: once the\n' \
    'chunk-smoothed descent flag g[4] > 0.5 for C1_K (10) consecutive steps with |g[0:2]| < C1_V (0.2) m/s, the policy is no longer consulted: xy v_des 0 (velocity damping), yaw held,\n' \
    'z_set ramps down at C1_VD (0.3) m/s from the latch height by C1_DROP_M (0.70 m; option A) then holds; base controller _u with w_clip 0.3. The result gains a "c1" field; KEEP_TRACKS also\n' \
    'saves C1 (N,) = 1 after the latch. C1_LATCH unset: kt_gc byte for byte in behaviour (the guarded lines never run)."""\n' + s
old = "        u, _ = gv.DirectGoalExpert._u(ctl, x[0:3], x[3:6], x[6:10], g[0:2], float(x[2] + g[2]), float(st.wrap(yaw + g[3])), w_clip=0.3 if g[4] > 0.5 else 0.4)\n"
new = ("        if C1 and not c1s['lat']:   # c1: latch test on the smoothed chunk\n"
       "            c1s['run'] = c1s['run'] + 1 if (g[4] > 0.5 and float(np.hypot(g[0], g[1])) < C1V) else 0\n"
       "            if c1s['run'] >= C1K: c1s.update(lat=True, k=k, z0=float(x[2]), yaw=yaw, z=float(x[2]))\n"
       "        if C1 and c1s['lat']:   # c1: committed descent, policy not consulted\n"
       "            c1s['z'] = min(c1s['z0'] + C1DROP, c1s['z'] + C1VD / 20.0)\n"
       "            u, _ = gv.DirectGoalExpert._u(ctl, x[0:3], x[3:6], x[6:10], np.zeros(2), c1s['z'], c1s['yaw'], w_clip=0.3)\n"
       "        else:\n"
       "    " + old)
s = rep(s, old, new)
s = rep(s, "    LC = os.environ.get(\"LOG_CMD\") == \"1\"; GC = []                                       # kt_gc: off by default\n",
        "    LC = os.environ.get(\"LOG_CMD\") == \"1\"; GC = []                                       # kt_gc: off by default\n"
        "    c1s = {'lat': False, 'run': 0, 'k': None}; C1L = []   # c1\n")
s = rep(s, "        LX.append(x.copy()); x = oz.DYN.step(x, u_prev, u);", "        LX.append(x.copy()); C1L.append(1 if c1s['lat'] else 0); x = oz.DYN.step(x, u_prev, u);")
s = rep(s, '**({"GC": np.array(GC)} if LC else {}))   # kt_gc', '**({"GC": np.array(GC)} if LC else {}), **({"C1": np.array(C1L, np.uint8)} if C1 else {}))   # kt_gc; c1')
s = rep(s, '    r.update({"id": s["id"], "yard": yard, "split": s["split"]}); return r\n',
        '    r.update({"id": s["id"], "yard": yard, "split": s["split"]})\n'
        '    if C1: r["c1"] = {"latched": c1s["lat"], "latch_k": c1s["k"], "latch_t_s": None if c1s["k"] is None else c1s["k"] / 20, "z_latch": c1s.get("z0"), "drop_m": C1DROP, "K": C1K, "V": C1V, "VD": C1VD}   # c1\n'
        '    return r\n')
s = rep(s, "def fly_one(args):\n", "C1 = os.environ.get('C1_LATCH') == '1'; C1K = int(os.environ.get('C1_K', '10')); C1V = float(os.environ.get('C1_V', '0.2')); C1DROP = float(os.environ.get('C1_DROP_M', '0.70')); C1VD = float(os.environ.get('C1_VD', '0.3'))   # c1\n\n\ndef fly_one(args):\n")
open(__import__("os").environ.get("FLAMBE_ROOT", "/path/to/flambe") + "/research/01_docs/think_1130/gate2_multi_kt_gc_c1.py", "w").write(s)
