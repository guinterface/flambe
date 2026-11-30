"""v2 (Lead 08:23 (a3); made by mk_oa_regen_v2.py from oa_regen_v1.py 3d571d07): recover() resumes per flight (row json beside each part), for the per-yard
data pieces. Nothing else changed. v1 docstring:
F278 (b), Direction C169 (Lead 03:38): DAgger relabel and recovery with the F271 (3)+A observation-aware teacher (oa_expert_v4.py, mode window), plus their tests. New file;
lead_g2_dagger_78v13o.py (mounted /s/lead_g2_dagger.py) and oa_expert_v3/v4 are imported, not edited. CPU only.
Both paths replay the student's own prefix into the teacher's observation state, so the teacher at a visited state knows exactly what it would have seen flying the student's path:
  relabel  per student flight, k = 0..n-1: Shadow observes X[k-1] (oa.observe = decide_oa's see() + F245 sighting update, no control); at a kept state k (exact clearance >= 0.30 m,
           plannable) the expert is built at x_k as relabel_one builds it (lead_g2_dagger_78v13o.py l654-682), oa.load() puts the shadow state in it (sightings shifted by -k: the
           WIN = 30 test stays the absolute step gap), the integrator is primed (one fixed step XP, U0 -> U0, as oa_gates_v6), then the same K = 20 rollout and label row as relabel_one.
           Per row also KN = the teacher-known flags of the 20 rollout steps (KN[:, 0] = known at x_k: the concept-mask flag). Same drops as relabel_one.
  recover  per takeover flight: Shadow observes the student's X[0..n-1] (takeover state XTK = step n), the expert is built at XTK as recover_one builds it (l722-746), oa.load(k0 = n),
           prime, then recover_one's closed loop (landed + HOLD_AFTER, ge.MAX_S = OA_MAX_S (300 s, as C148), or its own first contact) with KNOWN per frame.
  Limit (named on every output line): the teacher's search state (frontier target, route, blacklist, stuck counters) starts fresh at k / n; only the observation state is replayed.
  Limit: K=20 label chunk (rollout steps after a sighting hold door guidance; share reported).
Tests (test subcommand, one yard per call):
  T0 identity: oa_expert_v4 == oa_expert_v3 on the first N0 train starts, mode window, 300 s, primed per flight: every track array (T P V clr X G PH), KNOWN and every result field
     except wall_s equal.
  T1 (G1-type): ALL_SEEN relabel_oa == relabel_one (the reference primed after each build, as relabel_oa) on the first NREL flights of each run: idx and Y bit-equal;
     ALL_SEEN recover_oa == recover_one (primed after build, ge.MAX_S 120 in both) on the first NREL takeover flights of each run: X, G, PH bit-equal.
  T2 (G2-type): relabel_oa with the real door vs with the door moved (oa_gates_v6 cand(): 180 / 90 / 270 deg, first plannable wall; teacher input only: goals.json read through JShim
     and the F245 door centre). Rows k < km = min(first prefix sighting real, moved) whose 20 rollout steps are all unknown in BOTH runs: Y and KN byte-equal (gated). Rows k < km
     with a sighting inside the rollout: the K=20 band, counted, not gated. States kept in one run and dropped in the other (k < km): counted and reported, not gated.
usage (mounts as run_gates_v6.sh + /out):
  python3 oa_regen_v1.py relabel <tracks_s0 dir> <out dir> <tag> [NP]
  python3 oa_regen_v1.py recover <tracks_s0 dir> <out dir> <tag> [NP]
  python3 oa_regen_v1.py test <yard> <tracks dir,tracks dir> <out json> [NREL] [N0]
YARDS env = the yards to relabel / recover (comma list). G = /g2 (gate2, read-only)."""
import json, os, sys, time
import numpy as np

G = "/g2"; LIMS = "limit: K=20 label chunk; limit: search state fresh at the replay point"
XP = np.r_[0.0, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]   # the oa_gates_v6 prime state


def winit(yard, mem="window", all_seen=False, cap=None, door=None):
    sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/fz"); sys.path.insert(0, "/n"); sys.path.insert(0, "/s")
    import door_seen_expert_v2, lead_g2_dagger as lg
    lg.rl_winit(yard)
    import lead_expert_yard as ge, oa_expert_v4 as oa
    if cap is not None: ge.MAX_S = float(cap)
    if door is not None: shim(yard, door[0])
    if mem is not None: oa.install(yard, mem=mem, all_seen=all_seen, door_override=None if door is None else door[1])


def shim(yard, moved):   # oa_gates_v6 JShim: fly_one's json.load of goals.json returns the moved-door goals (None = real)
    import lead_expert_yard as ge
    class JShim:
        @staticmethod
        def load(f, *a, **k):
            d = json.load(f, *a, **k)
            return moved if (moved is not None and getattr(f, "name", "").endswith(f"{yard}/goals.json")) else d
        def __getattr__(self, n): return getattr(json, n)
    ge.json = JShim() if moved is not None else json


def prime():
    import obs_relabel_z as oz, lead_expert_yard as ge
    oz.DYN.step(XP, ge.U0, ge.U0)


def relabel_oa_one(args):
    td, yard, m = args
    import obs_relabel_z as oz, goal_expert_v4 as gv, lead_expert_yard as ge, gate0b_student as st, lead_g2_dagger as lg, oa_expert_v4 as oa
    z = np.load(f"{td}/{yard}/{m['id']}.npz"); X, clr = z["X"], z["clr"][:len(z["X"])]
    sh = oa.Shadow(); idx, Y, KN = [], [], []; n_clr = n_plan = 0; errs = {}; nr = []
    for k in range(len(X)):
        if k > 0: oa.observe(sh, X[k - 1], k - 1)   # prefix X[0..k-1]; x_k itself is observed by the rollout's first decide()
        if clr[k] < 0.30:
            n_clr += 1; continue
        x = X[k].copy()
        try:
            r = ge.fly_one(dict(m, pos=x[:3].tolist(), _build_only=True, _cache=lg._CACHE, _relabel=True))
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"}
        if isinstance(r, dict) or r[0].pose is None:
            n_plan += 1; key = (r.get("error", "no route") if isinstance(r, dict) else "no route")[:70]; errs[key] = errs.get(key, 0) + 1
            nr.append([k] + [round(float(v), 2) for v in x[:3]] + [round(float(clr[k]), 2), key]); continue
        ex, cache = r[0], r[2]; oa.load(ex, sh, k); prime(); oa.pop_known()
        XR, GR, PH = [], [], []; u_prev = ge.U0.copy(); xr = x.copy()
        for j in range(st.K):
            oz.dv.maybe_replan(ex, xr, cache); u = ex.decide(j / 20, xr.copy())
            XR.append(xr.copy()); GR.append(np.asarray(ex._guid, float)); PH.append(gv.PHASE_ID.get(ex.phase, 6))
            xr = oz.DYN.step(xr, u_prev, u); u_prev = u
        XR, GR, PH = np.array(XR), np.array(GR), np.array(PH)
        g = np.c_[GR[:, 0], GR[:, 1], GR[:, 2] - XR[:, 2], st.wrap(GR[:, 3] - st.yaw_of(XR[:, 6:10])), (PH == 2).astype(float)]
        kn = oa.pop_known(); kn = np.r_[kn, np.zeros(max(0, st.K - len(kn)), np.uint8)][:st.K]
        idx.append(k); Y.append(g.reshape(-1).astype(np.float32)); KN.append(kn)
    if len(X): oa.observe(sh, X[-1], len(X) - 1)
    return {"id": m["id"], "yard": yard, "idx": np.array(idx, int), "Y": np.array(Y, np.float32).reshape(-1, st.K * 5), "KN": np.array(KN, np.uint8).reshape(-1, st.K),
            "visited": int(len(X)), "dropped_clearance": n_clr, "dropped_no_plan": n_plan, "errors": errs, "noroute": nr,
            "first_prefix_k": getattr(sh, "_oa_first", None)}


def recover_oa_one(args):
    td, yard, sid, PD = args
    import obs_relabel_z as oz, goal_expert_v4 as gv, lead_expert_yard as ge, visual_expert_syn as ve, lead_g2_dagger as lg, oa_expert_v4 as oa
    from score import clearance_fn
    zz = np.load(f"{td}/{yard}/{sid}.npz"); XST = zz["X"].reshape(-1, 10); x = np.asarray(zz["XTK"], float); n = len(XST)
    sh = oa.Shadow()
    for j in range(n): oa.observe(sh, XST[j], j)
    try:
        b = ge.fly_one(dict(id=sid, split="train", pos=x[:3].tolist(), yaw=0.0, _build_only=True, _relabel=True, _cache=lg._CACHE))
    except Exception as e:
        b = {"error": f"{type(e).__name__}: {e}"}
    if isinstance(b, dict) or b[0].pose is None:
        return {"id": sid, "yard": yard, "error": (b.get("error", "no route") if isinstance(b, dict) else "no route")[:90]}
    ex, goals, cache = b; oa.load(ex, sh, n); prime(); oa.pop_known(); u_prev = ge.U0.copy(); cl = clearance_fn(yard)
    XS, GS, PH = [], [], []; k_land = None; first_c = None
    for k in range(int(ge.MAX_S * ve.HZ_CTL)):
        if float(cl(x[None, :3])[0]) < 0.30: first_c = k; break
        oz.dv.maybe_replan(ex, x, cache); u = ex.decide(k / ve.HZ_CTL, x.copy())
        XS.append(x.copy()); GS.append(np.asarray(ex._guid, float)); PH.append(gv.PHASE_ID.get(ex.phase, 6))
        if ex.landed and k_land is None: k_land = k
        if k_land is not None and (k - k_land) >= ge.HOLD_AFTER * ve.HZ_CTL: break
        x = oz.DYN.step(x, u_prev, u); u_prev = u
    kn = oa.pop_known()[:len(XS)]
    out = {"X": np.array(XS).reshape(-1, 10), "G": np.array(GS).reshape(-1, 4), "PH": np.array(PH, int), "KNOWN": kn}
    if PD is not None:
        p = f"{PD}/{yard}__{sid}.npz"; np.savez_compressed(p[:-4] + ".tmp.npz", **out); os.replace(p[:-4] + ".tmp.npz", p)
    row = {"id": sid, "yard": yard, "frames": len(XS), "landed": k_land is not None, "contact": first_c is not None, "success": k_land is not None and first_c is None,
           "first_prefix_k": getattr(sh, "_oa_first", None), "known_share": round(float(kn.mean()), 4) if len(kn) else None}
    if PD is not None: q = f"{PD}/{yard}__{sid}.json"; json.dump(row, open(q[:-5] + ".tmp.json", "w"), default=int); os.replace(q[:-5] + ".tmp.json", q)   # v2: row beside the part
    return dict(row, _arr=None if PD is not None else out)


def _yards():
    return [y for y in os.environ["YARDS"].split(",") if y]


def _starts(y):
    import lead_g2_dagger as lg
    return lg.train_starts(G, y)


def relabel(td, OUT, tag, NP):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    winit(_yards()[0], mem=None); import lead_g2_dagger as lg
    PD = f"{OUT}/relabel_oa_{tag}_parts"; os.makedirs(PD, exist_ok=True)
    def part_ok(y, i):
        try:
            with np.load(f"{PD}/{y}__{i}.npz") as z: z["X"], z["Y"], z["KN"], z["R"]
            return True
        except Exception: return False
    S = [(y, s) for y in _yards() for s in _starts(y) if os.path.exists(f"{td}/{y}/{s['id']}.json")]
    done = {(y, s["id"]) for y, s in S if part_ok(y, s["id"])}
    print(f"[oa relabel {tag}] {LIMS}; parts {PD}: {len(done)} of {len(S)} flights done, {len(S) - len(done)} to relabel; {NP} processes per yard", flush=True)
    t0 = time.time(); n = len(done)
    for y in dict.fromkeys(y for y, _ in S):
        todo = [s for yy, s in S if yy == y and (y, s["id"]) not in done]
        if not todo: continue
        with ProcessPoolExecutor(min(NP, len(todo)), mp_context=get_context("spawn"), initializer=winit, initargs=(y,)) as p:
            for r in p.map(relabel_oa_one, [(td, y, s) for s in todo], chunksize=1):
                X = np.load(f"{td}/{y}/{r['id']}.npz")["X"]
                row = {k: r[k] for k in ("id", "yard", "visited", "dropped_clearance", "dropped_no_plan", "errors", "noroute", "first_prefix_k")} | {"kept": int(len(r["idx"])), "known_rows": int(r["KN"][:, 0].sum()) if len(r["KN"]) else 0}
                tmp = f"{PD}/{y}__{r['id']}.tmp.npz"; np.savez(tmp, X=X[r["idx"]].astype(np.float32), Y=r["Y"], KN=r["KN"], R=json.dumps(row, default=int))
                os.replace(tmp, f"{PD}/{y}__{r['id']}.npz"); n += 1
                if n % 50 == 0 or len(S) < 50: print(f"[oa relabel {tag}] {n}/{len(S)} {y} {r['id']} kept {row['kept']}/{row['visited']} known {row['known_rows']} ({time.time() - t0:.0f}s)", flush=True)
    Xs, Ys, Ks, Yd, R = [], [], [], [], []
    for y, s in S:
        with np.load(f"{PD}/{y}__{s['id']}.npz") as z: Xs.append(z["X"].reshape(-1, 10)); Ys.append(z["Y"]); Ks.append(z["KN"].reshape(-1, 20)); R.append(json.loads(str(z["R"])))
        Yd += [y] * len(Xs[-1])
    out = f"{OUT}/dag_oa_{tag}.npz"; X = np.concatenate(Xs).astype(np.float32); Y = np.concatenate(Ys).astype(np.float32); KN = np.concatenate(Ks).astype(np.uint8)
    np.savez_compressed(out[:-4] + ".tmp.npz", X=X, Y=Y, KN=KN, yard=np.array(Yd), flight=np.concatenate([np.full(len(a), i, np.int32) for i, a in enumerate(Xs)]))
    os.replace(out[:-4] + ".tmp.npz", out)
    log = {"tag": tag, "tracks": td, "limits": LIMS, "flights": len(R), "yards": len(set(r["yard"] for r in R)), "visited": sum(r["visited"] for r in R), "kept": int(len(X)),
           "known_rows": int(KN[:, 0].sum()), "rows_with_known_in_rollout": int(KN.any(1).sum()), "dropped_clearance_lt_0.30": sum(r["dropped_clearance"] for r in R),
           "dropped_no_plan": sum(r["dropped_no_plan"] for r in R), "wall_s": round(time.time() - t0), "per_yard": lg.per_yard(R), "per_flight": R}
    json.dump(log, open(out[:-4] + ".json", "w"), default=int)
    print("OA_RELABEL_DONE", json.dumps({k: v for k, v in log.items() if k not in ("per_flight", "per_yard")}), flush=True)


def recover(td, OUT, tag, NP):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    cap = float(os.environ.get("OA_MAX_S", "300")); winit(_yards()[0], mem=None); import gate0b_student as st
    PD = f"{OUT}/recover_oa_{tag}"; os.makedirs(PD, exist_ok=True); t0 = time.time(); res = []; why = {}
    for y in _yards():
        J = []
        for s in _starts(y):
            q = f"{td}/{y}/{s['id']}.json"
            if os.path.exists(q):
                r = json.load(open(q))
                if r.get("outcome") == "takeover": J.append(s["id"]); why[(y, s["id"])] = r["takeover"]["reason"]
        isdone = lambda i: os.path.exists(f"{PD}/{y}__{i}.npz") and os.path.exists(f"{PD}/{y}__{i}.json")   # v2: resume
        res += [json.load(open(f"{PD}/{y}__{i}.json")) for i in J if isdone(i)]; J = [i for i in J if not isdone(i)]
        if not J: continue
        print(f"[oa recover {tag}] {LIMS}; cap {cap:g} s; {y}: {len(J)} takeover states, {min(NP, len(J))} processes", flush=True)
        with ProcessPoolExecutor(min(NP, len(J)), mp_context=get_context("spawn"), initializer=winit, initargs=(y, "window", False, cap)) as p:
            res += list(p.map(recover_oa_one, [(td, y, i, PD) for i in J], chunksize=1))
    ok = [r for r in res if "error" not in r]; Xs, Ys, Ks, Yd, Fl = [], [], [], [], []
    for n, r in enumerate(ok):
        z = np.load(f"{PD}/{r['yard']}__{r['id']}.npz")
        if len(z["X"]): Xs.append(z["X"]); Ys.append(st.labels(z["X"], z["G"], z["PH"])); Ks.append(z["KNOWN"]); Yd += [r["yard"]] * len(z["X"]); Fl.append(np.full(len(z["X"]), n, np.int32))
    out = f"{OUT}/rec_oa_{tag}.npz"
    X = np.concatenate(Xs).astype(np.float32) if Xs else np.zeros((0, 10), np.float32); Y = np.concatenate(Ys).astype(np.float32) if Ys else np.zeros((0, st.K * 5), np.float32)
    KN = np.concatenate(Ks).astype(np.uint8) if Ks else np.zeros(0, np.uint8)
    np.savez_compressed(out[:-4] + ".tmp.npz", X=X, Y=Y, KNOWN=KN, yard=np.array(Yd), flight=np.concatenate(Fl) if Fl else np.zeros(0, np.int32)); os.replace(out[:-4] + ".tmp.npz", out)
    per = {q: {"n": sum(why[(r["yard"], r["id"])] == q for r in res), "plannable": sum(why[(r["yard"], r["id"])] == q for r in ok)} for q in ("clr", "dev", "pred")}
    log = {"tag": tag, "tracks": td, "limits": LIMS, "cap_s": cap, "takeovers": len(res), "plannable": len(ok), "plannable_share": round(len(ok) / max(1, len(res)), 4),
           "success": sum(r["success"] for r in ok), "contact": sum(r["contact"] for r in ok), "frames": int(len(X)), "known_frames": int(KN.sum()),
           "per_reason": per, "wall_s": round(time.time() - t0), "flights": [{k: v for k, v in r.items() if k != "_arr"} for r in res]}   # v2: resumed rows included
    json.dump(log, open(out[:-4] + ".json", "w"), default=float)
    print("OA_RECOVER_DONE", json.dumps({k: v for k, v in log.items() if k != "flights"}), flush=True)


def cand_moved(yard, deg):   # oa_gates_v6.py cand(), unchanged logic: door rotated deg about house_center_ned, face snapped onto that wall of house_rect_ned
    import copy
    GJ = json.load(open(f"/workspace/synth_yards/yards/{yard}/goals.json")); c = np.asarray(GJ["house_center_ned"], float)
    RECT = json.load(open(f"/workspace/synth_yards/yards/{yard}/survey.json"))["house_rect_ned"][:4]
    D0 = [g for g in GJ["goals"] if g["id"] == "door"][0]; F0 = np.asarray(D0["face_ned"], float); N0 = np.asarray(D0["normal_ned"], float)
    a = np.radians(deg); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); n = R @ N0
    f = np.r_[c[:2], F0[2]] + R @ (F0 - np.r_[c[:2], F0[2]]); ax = int(np.argmax(np.abs(n[:2])))
    if abs(abs(n[ax]) - 1) > 1e-6: return None
    f[ax] = RECT[2 * ax + (1 if n[ax] > 0 else 0)]; lo_, hi_ = RECT[2 * (1 - ax)] + 1.0, RECT[2 * (1 - ax) + 1] - 1.0; f[1 - ax] = float(np.clip(f[1 - ax], lo_, hi_))
    mv_ = copy.deepcopy(GJ); d_ = [g for g in mv_["goals"] if g["id"] == "door"][0]; mvp = lambda p: (f + R @ (np.asarray(p, float) - F0)).tolist()
    for kk in ("face_ned", "hover_ned", "land_ned", "standoff_ned", "center_ned"): d_[kk] = mvp(d_[kk])
    d_["normal_ned"] = (R @ N0).tolist(); d_["points_ned"] = [mvp(p) for p in d_["points_ned"]]; return mv_, d_


def test(yard, tds, OUTJ, NREL, N0):
    winit(yard, mem=None)
    import lead_g2_dagger as lg, lead_expert_yard as ge, oa_expert_v3 as o3, oa_expert_v4 as o4
    rep = {"yard": yard, "limits": LIMS, "runs": tds, "nrel": NREL, "n0": N0}; TR = _starts(yard)
    os.makedirs("/out/tracks", exist_ok=True)
    def fly(mod, starts):   # oa_gates_v6 flyall, primed per flight, 300 s
        R = {}
        for m in starts:
            prime(); mod.pop_known(); r = ge.fly_one(dict(m)); p = f"/out/tracks/{m['id']}.npz"; z = dict(np.load(p)) if os.path.exists(p) else {}
            if os.path.exists(p): os.remove(p)
            R[m["id"]] = (r, z, mod.pop_known())
        return R
    # T0 identity v4 == v3
    t0 = time.time(); ge.MAX_S = 300.0; S0 = [m for m in json.load(open(f"{G}/{yard}/starts.json"))["starts"] if m["split"] == "train"][:N0]
    o3.install(yard, mem="window"); A = fly(o3, S0); o3.uninstall(); o4.install(yard, mem="window"); B = fly(o4, S0); o4.uninstall()
    def eq(a, b):
        return set(a[1]) == set(b[1]) and all(np.array_equal(a[1][k], b[1][k]) for k in a[1]) and np.array_equal(a[2], b[2]) and \
            {k: v for k, v in a[0].items() if k != "wall_s"} == {k: v for k, v in b[0].items() if k != "wall_s"}
    rep["T0_v4_eq_v3"] = {"flights": len(S0), "equal": sum(eq(A[i], B[i]) for i in A), "steps": int(sum(len(A[i][1].get("X", [])) for i in A)), "wall_s": round(time.time() - t0, 1)}
    rep["T0_v4_eq_v3"]["pass"] = rep["T0_v4_eq_v3"]["equal"] == len(S0)
    print("OA_T0 " + json.dumps(rep["T0_v4_eq_v3"]), flush=True)
    # T1 ALL_SEEN relabel_oa / recover_oa == primed relabel_one / recover_one
    ge.MAX_S = 120.0; orig_fly = ge.fly_one
    def fly_primed(m):
        r = orig_fly(m)
        if m.get("_build_only") and not isinstance(r, dict): prime()
        return r
    t1 = {"relabel_flights": 0, "relabel_equal": 0, "relabel_rows": 0, "recover_flights": 0, "recover_equal": 0, "recover_frames": 0, "unequal": []}; t0 = time.time()
    for td in tds:
        ids = [s for s in TR if os.path.exists(f"{td}/{yard}/{s['id']}.json")]
        tk = [s["id"] for s in ids if json.load(open(f"{td}/{yard}/{s['id']}.json")).get("outcome") == "takeover"][:NREL]
        for s in ids[:NREL]:
            ge.fly_one = fly_primed; a = lg.relabel_one((td, yard, s)); ge.fly_one = orig_fly
            o4.install(yard, mem="window", all_seen=True); b = relabel_oa_one((td, yard, s)); o4.uninstall()
            ok = np.array_equal(a["idx"], b["idx"]) and np.array_equal(a["Y"], b["Y"]); t1["relabel_flights"] += 1; t1["relabel_equal"] += int(ok); t1["relabel_rows"] += int(len(a["idx"]))
            if not ok: t1["unequal"].append(["relabel", td, s["id"]])
        for i in tk:
            PDr = "/out/rec_ref"; os.makedirs(PDr, exist_ok=True)
            ge.fly_one = fly_primed; a = lg.recover_one((td, yard, i, PDr)); ge.fly_one = orig_fly
            o4.install(yard, mem="window", all_seen=True); b = recover_oa_one((td, yard, i, None)); o4.uninstall()
            if "error" in a or "error" in b: ok = ("error" in a) == ("error" in b)
            else:
                za = np.load(f"{PDr}/{yard}__{i}.npz"); zb = b["_arr"]; ok = all(np.array_equal(za[k], zb[k]) for k in ("X", "G", "PH")); t1["recover_frames"] += int(len(za["X"]))
            t1["recover_flights"] += 1; t1["recover_equal"] += int(ok)
            if not ok: t1["unequal"].append(["recover", td, i])
    t1["pass"] = t1["relabel_equal"] == t1["relabel_flights"] and t1["recover_equal"] == t1["recover_flights"]; t1["wall_s"] = round(time.time() - t0, 1); rep["T1_all_seen"] = t1
    print("OA_T1 " + json.dumps(t1), flush=True)
    # T2 moved door
    t0 = time.time(); mv = None; tried = []
    for deg in (180, 90, 270):
        cd = cand_moved(yard, deg)
        if cd is None: tried.append({"deg": deg, "plannable": False}); continue
        shim(yard, cd[0]); ge.MAX_S = 300.0
        try: rb = ge.fly_one(dict(TR[0], _build_only=True)); okp = not isinstance(rb, dict) and rb[0].pose is not None
        except Exception: okp = False
        shim(yard, None); tried.append({"deg": deg, "plannable": bool(okp)})
        if okp: mv = cd; break
    t2 = {"tried": tried, "testable": mv is not None, "flights": 0, "rows_gated": 0, "rows_gated_equal": 0, "rows_k20_band": 0, "rows_k20_band_unequal": 0,
          "states_kept_in_one_run_only": 0, "nothing_to_compare_k0": 0, "unequal": [], "limits": LIMS}
    if mv is not None:
        for td in tds:
            for s in [s for s in TR if os.path.exists(f"{td}/{yard}/{s['id']}.json")][:NREL]:
                lg._CACHE.clear(); o4.install(yard, mem="window"); a = relabel_oa_one((td, yard, s)); o4.uninstall(); lg._CACHE.clear()   # route cache key is the goal id "door": never shared between the real and the moved door
                shim(yard, mv[0]); o4.install(yard, mem="window", door_override=mv[1]); b = relabel_oa_one((td, yard, s)); o4.uninstall(); shim(yard, None); lg._CACHE.clear()
                km = min(v for v in (a["first_prefix_k"], b["first_prefix_k"], a["visited"]) if v is not None); t2["flights"] += 1
                if km == 0: t2["nothing_to_compare_k0"] += 1; continue
                ia = {int(k): j for j, k in enumerate(a["idx"]) if k < km}; ib = {int(k): j for j, k in enumerate(b["idx"]) if k < km}; t2["states_kept_in_one_run_only"] += len(set(ia) ^ set(ib))
                for k in sorted(set(ia) & set(ib)):
                    ja, jb = ia[k], ib[k]; same = np.array_equal(a["Y"][ja], b["Y"][jb]) and np.array_equal(a["KN"][ja], b["KN"][jb])
                    if a["KN"][ja].any() or b["KN"][jb].any(): t2["rows_k20_band"] += 1; t2["rows_k20_band_unequal"] += int(not same); continue
                    t2["rows_gated"] += 1; t2["rows_gated_equal"] += int(same)
                    if not same and len(t2["unequal"]) < 10: t2["unequal"].append([td, s["id"], k])
        t2["pass"] = t2["rows_gated_equal"] == t2["rows_gated"]
    else: t2["pass"] = None
    t2["wall_s"] = round(time.time() - t0, 1); rep["T2_moved_door"] = t2
    print("OA_T2 " + json.dumps(t2), flush=True)
    json.dump(rep, open(OUTJ, "w"), indent=1, default=int); print("OA_REGEN_TEST_DONE " + yard + " " + LIMS, flush=True)


if __name__ == "__main__":
    md, a = sys.argv[1], sys.argv[2:]
    if md == "relabel": relabel(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 8)
    elif md == "recover": recover(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 8)
    elif md == "test": test(a[0], a[1].split(","), a[2], int(a[3]) if len(a) > 3 else 10, int(a[4]) if len(a) > 4 else 3)
    else: sys.exit(f"unknown mode {md}")
