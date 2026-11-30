"""F253 S4s relabel v2 (Lead 11-28 23:2x, Direction C132; worker 11-28): lead_s4_relabel_v1b.py df155796 + stream modes (dag / rec / merge unchanged).
  stream <out> [NP]         every stream flight (41 stream yards, train split, expert success, min clearance >= 0.30: h13_stream_pools / gate2_multi.yard_data
                            order; syn_034-037 tracks from gate2/<y>_v4) is RE-FLOWN label-only: the expert built at the start exactly as lead_expert_yard.fly_one
                            builds it for the data flight (fresh route cache per flight, start pos / yaw), then fly_one's own loop restated with step_hook:
                            DoorYaw still flies; per frame the S4=v4 and S4=los yaw targets are recorded. -> <out>/stream/<yard>__<id>.npz (eqX, eqG, eqPH, A4, AL)
                            YARDS_ONLY limits the yards; a yard is one batch; the cpu budget is checked by the runner before the container starts.
  smerge <out>              per yard: G1 = every flight's re-fly X, G, PH equal to the stored track byte for byte; G3 = labels with column 3 replaced equal
                            the stored labels in every non-yaw column; G2 dose = share of frames whose step-0 yaw label changes by > 0.05 rad (and
                            any-step share). For G1-pass yards writes <out>/s4s_<yard>.npz: ids, n (frames per flight), g3_los, g3_v4 (float64 per frame,
                            yard_data order). Loader: Y = gate0b_student.labels(X, G with G[:, 3] = g3, PH). -> <out>/s4s_merge.json
v1b header follows.
F252 S4 honest-yaw relabel v1b: v1 f1eb8772 + ONE change in merge only: a flight whose stored track X is empty (shape (0,), r78 syn_013 g336, 0 states)
is reshaped to (0, 10) before concatenation (v1 merge stopped there: ValueError). dag / rec modes unchanged; v1 parts are reused.
v1 header follows.
F252 S4 honest-yaw relabel v1 (Lead 11-28 22:1x, Direction C130; worker 11-28). New file. CPU only, read-only on gate2 except <out>.
Base: lead_g2_dagger_78v11.py acda46ff (mounted at /s/lead_g2_dagger.py, imported, not changed); its rl_winit / relabel_one / recover_one equal
lead_g2_dagger_78v7.py bc9549f3's (the r78 round 1 files) and made the f82 n16_v1 files. relabel_one and recover_one are restated below with ONE hook.
Hook: at every expert step, BEFORE decide(), note the phase; AFTER decide() (which sets ex._guid from DoorYaw's blind bearing and moves the drone in
the label rollout exactly as before), when that phase was cruise (the only phase whose decide() calls _yaw_des), compute two extra yaw targets at the
same state:
  v4  : goal_expert_v4.DirectGoalExpert._yaw_des (1adf0d67 l138-153) called on the same expert: door look point while g3.los is clear (5-frame
        hysteresis), else the route point 3 m ahead; YAW_BLEND (1.0, 2.5) m to the face yaw near the goal.
  los : DoorYaw's rule (bearing to the look point beyond 0.5 m, else the face yaw) with the look point replaced by the route point 3 m ahead while
        g3.los is not clear (same 5-frame hysteresis, own counter). No blend.
In approach / descent / abort both equal the guid yaw. Labels: yaw column = wrap(target - yaw at that rolled state); vx, vy, dz, descent flag and the
rollout itself are untouched (so they stay byte-identical). OFF = the guid yaw = the current label.
Modes:
  dag <run dir> <tag> <out> [NP]   every flight of <run dir>/fly/dag_s0.json per_flight (order kept): relabel_one with the hook on
                                    <run dir>/fly/tracks_s0/<yard>/<id>.npz -> <out>/<tag>/<yard>__<id>.npz (idx, Y off, Y v4, Y los)
  rec <run dir> <tag> <out> [NP]   every plannable flight of <run dir>/fly/rec_s0.json (order kept): recover_one with the hook -> <out>/<tag>/<yard>__<id>.npz
                                    (X, G, PH off, G3 v4, G3 los)
  merge <run dir> <tag> <out>      off-identity (Y off assembled in the file's order == stored dag_s0.npz / rec_s0.npz Y, byte for byte; rec also X)
                                    and counts; writes <out>/<tag>/s4_<v4|los>_<dag|rec>_s0.npz (X, Y, yard, flight; Y = stored Y with the yaw
                                    column replaced) and <out>/<tag>_merge.json
  YARDS_ONLY=<y1,y2>  restricts dag / rec / merge to those yards (identity test on syn_002).
"""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, "/s")
import lead_g2_dagger as lg                     # v11, unchanged

G = "/g2"; K = 20


def s4_targets(ex, pos):
    import goal_expert_v4 as gv, visual_expert_syn as ve
    g3 = gv.g3; pos = np.asarray(pos, float)
    yv4 = float(gv.DirectGoalExpert._yaw_des(ex, pos))                              # v4's own function, its own _los / _los_n on ex
    clear = g3.los(ex.gr, pos, ex.pts)                                              # los: same hysteresis code, own counter
    ex._s4n = getattr(ex, "_s4n", 0) + (1 if clear != getattr(ex, "_s4l", clear) else -getattr(ex, "_s4n", 0))
    if not hasattr(ex, "_s4l") or ex._s4n >= 5:
        ex._s4l = clear; ex._s4n = 0
    look = ex.pose["look"] if ex._s4l else ex._at(ex.seg, ex._t_on_seg, 3.0)[0]
    d = np.asarray(look)[:2] - pos[:2]
    ylos = math.atan2(d[1], d[0]) if float(np.linalg.norm(d)) > 0.5 else float(ex.pose["yaw"])
    return yv4, float(ylos)


def step_hook(ex, xr, oz, cache, t):
    ph0 = ex.phase; oz.dv.maybe_replan(ex, xr, cache); ph0 = ex.phase
    u = ex.decide(t, xr.copy()); gy = float(ex._guid[3])
    if ph0 == "cruise": yv4, ylos = s4_targets(ex, xr[:3])
    else: yv4 = ylos = gy
    return u, gy, yv4, ylos


def relabel_one(args):
    """lg.relabel_one restated + hook"""
    td, yard, m = args
    import obs_relabel_z as oz, goal_expert_v4 as gv, lead_expert_yard as ge, gate0b_student as st
    z = np.load(f"{td}/{yard}/{m['id']}.npz"); X, clr = z["X"], z["clr"][:len(z["X"])]
    idx, Y, Y4, YL = [], [], [], []
    for k in range(len(X)):
        if clr[k] < 0.30: continue
        x = X[k].copy()
        try:
            r = ge.fly_one(dict(m, pos=x[:3].tolist(), _build_only=True, _cache=lg._CACHE, _relabel=True))
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"}
        if isinstance(r, dict) or r[0].pose is None: continue
        ex, cache = r[0], r[2]
        XR, GR, PH, A4, AL = [], [], [], [], []; u_prev = ge.U0.copy(); xr = x.copy()
        for j in range(st.K):
            u, gy, yv4, ylos = step_hook(ex, xr, oz, cache, j / 20)
            XR.append(xr.copy()); GR.append(np.asarray(ex._guid, float)); PH.append(gv.PHASE_ID.get(ex.phase, 6)); A4.append(yv4); AL.append(ylos)
            xr = oz.DYN.step(xr, u_prev, u); u_prev = u
        XR, GR, PH, A4, AL = np.array(XR), np.array(GR), np.array(PH), np.array(A4), np.array(AL)
        yw = st.yaw_of(XR[:, 6:10])
        g = np.c_[GR[:, 0], GR[:, 1], GR[:, 2] - XR[:, 2], st.wrap(GR[:, 3] - yw), (PH == 2).astype(float)]
        g4 = g.copy(); g4[:, 3] = st.wrap(A4 - yw); gl = g.copy(); gl[:, 3] = st.wrap(AL - yw)
        idx.append(k); Y.append(g.reshape(-1).astype(np.float32)); Y4.append(g4.reshape(-1).astype(np.float32)); YL.append(gl.reshape(-1).astype(np.float32))
    f = lambda a: np.array(a, np.float32).reshape(-1, st.K * 5)
    return {"id": m["id"], "yard": yard, "idx": np.array(idx, int), "Y": f(Y), "Y4": f(Y4), "YL": f(YL)}


def recover_one(args):
    """lg.recover_one restated + hook (frames written to the return value, not to the recover dir)"""
    td, yard, sid = args
    import obs_relabel_z as oz, goal_expert_v4 as gv, lead_expert_yard as ge, visual_expert_syn as ve
    from score import clearance_fn
    x = np.asarray(np.load(f"{td}/{yard}/{sid}.npz")["XTK"], float)
    try:
        b = ge.fly_one(dict(id=sid, split="train", pos=x[:3].tolist(), yaw=0.0, _build_only=True, _relabel=True, _cache=lg._CACHE))
    except Exception as e:
        b = {"error": f"{type(e).__name__}: {e}"}
    if isinstance(b, dict) or b[0].pose is None:
        return {"id": sid, "yard": yard, "error": (b.get("error", "no route") if isinstance(b, dict) else "no route")[:90]}
    ex, goals, cache = b; u_prev = ge.U0.copy(); cl = clearance_fn(yard)
    XS, GS, PH, A4, AL = [], [], [], [], []; k_land = None
    for k in range(int(ge.MAX_S * ve.HZ_CTL)):
        if float(cl(x[None, :3])[0]) < 0.30: break
        u, gy, yv4, ylos = step_hook(ex, x, oz, cache, k / ve.HZ_CTL)
        XS.append(x.copy()); GS.append(np.asarray(ex._guid, float)); PH.append(gv.PHASE_ID.get(ex.phase, 6)); A4.append(yv4); AL.append(ylos)
        if ex.landed and k_land is None: k_land = k
        if k_land is not None and (k - k_land) >= ge.HOLD_AFTER * ve.HZ_CTL: break
        x = oz.DYN.step(x, u_prev, u); u_prev = u
    return {"id": sid, "yard": yard, "X": np.array(XS).reshape(-1, 10), "G": np.array(GS).reshape(-1, 4), "PH": np.array(PH, int), "A4": np.array(A4), "AL": np.array(AL)}


def only(y): return (not os.environ.get("YARDS_ONLY")) or y in os.environ["YARDS_ONLY"].split(",")


def flights(RD, kind):
    if kind == "dag":
        return [(r["yard"], r["id"]) for r in json.load(open(f"{RD}/fly/dag_s0.json"))["per_flight"]]
    return [(r["yard"], r["id"]) for r in json.load(open(f"{RD}/fly/rec_s0.json"))["flights"] if "error" not in r]


def run(kind, RD, tag, OUT, NP):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    PD = f"{OUT}/{tag}"; os.makedirs(PD, exist_ok=True); td = f"{RD}/fly/tracks_s0"; t0 = time.time(); n = 0
    F = [(y, i) for y, i in flights(RD, kind) if only(y)]
    for y in dict.fromkeys(y for y, _ in F):
        todo = [i for yy, i in F if yy == y and not os.path.exists(f"{PD}/{y}__{i}.npz")]
        if not todo: continue
        S = {s["id"]: s for s in lg.train_starts(G, y)}
        args = [(td, y, S[i]) for i in todo] if kind == "dag" else [(td, y, i) for i in todo]
        with ProcessPoolExecutor(min(NP, len(todo)), mp_context=get_context("spawn"), initializer=lg.rl_winit, initargs=(y,)) as p:
            for r in p.map(relabel_one if kind == "dag" else recover_one, args, chunksize=1):
                tmp = f"{PD}/{y}__{r['id']}.tmp.npz"; np.savez(tmp, **{k: v for k, v in r.items() if isinstance(v, np.ndarray)}, err=r.get("error", ""))
                os.replace(tmp, f"{PD}/{y}__{r['id']}.npz"); n += 1
        print(f"[s4 {kind} {tag}] {y}: {len(todo)} flights, total {n} ({time.time() - t0:.0f}s)", flush=True)
    print(f"S4_{kind.upper()}_DONE {tag} flights {n} wall {time.time() - t0:.0f}s", flush=True)


def merge(RD, tag, OUT):
    import gate0b_student as st
    kind = "dag" if tag.endswith("dag") else "rec"; F = flights(RD, kind); src = np.load(f"{RD}/fly/{kind}_s0.npz")
    Xs, Y0, Y4, YL = [], [], [], []
    for y, i in F:
        if not only(y): continue
        z = np.load(f"{OUT}/{tag}/{y}__{i}.npz")
        if kind == "dag":
            T = np.load(f"{RD}/fly/tracks_s0/{y}/{i}.npz")["X"]; Xs.append(T[z["idx"]].reshape(-1, 10).astype(np.float32)); Y0.append(z["Y"]); Y4.append(z["Y4"]); YL.append(z["YL"])
        else:
            assert str(z["err"]) == "", (y, i, str(z["err"]))
            X, Gd, PH = z["X"], z["G"], z["PH"]; Xs.append(X.astype(np.float32)); Y0.append(st.labels(X, Gd, PH))
            G4 = Gd.copy(); G4[:, 3] = z["A4"]; GL = Gd.copy(); GL[:, 3] = z["AL"]; Y4.append(st.labels(X, G4, PH)); YL.append(st.labels(X, GL, PH))
    X, Y0, Y4, YL = [np.concatenate(a).astype(np.float32) for a in (Xs, Y0, Y4, YL)]
    sel = np.flatnonzero(np.isin(src["yard"].astype(str), [y for y, _ in F if only(y)])) if os.environ.get("YARDS_ONLY") else np.arange(len(src["Y"]))
    SY, SX = src["Y"][sel], src["X"][sel]
    ident = {"rows_stored": int(len(sel)), "rows_made": int(len(Y0)), "Y_bytes_equal": bool(len(Y0) == len(sel) and Y0.tobytes() == SY.tobytes()),
             "X_bytes_equal": bool(len(X) == len(sel) and X.tobytes() == SX.tobytes())}
    if len(Y0) == len(sel): ident["Y_rows_differing"] = int((Y0 != SY).any(1).sum()); ident["Y_max_abs_diff"] = float(np.abs(Y0 - SY).max()) if len(Y0) else 0.0
    yc = np.arange(K) * 5 + 3; res = {"tag": tag, "file": f"{RD}/fly/{kind}_s0.npz", "identity_off": ident, "counts": {}}
    for nm, YS in (("v4", Y4), ("los", YL)):
        assert np.array_equal(np.delete(YS, yc, 1), np.delete(Y0, yc, 1)), "non-yaw columns changed"
        dy = np.abs(st.wrap(YS[:, yc] - Y0[:, yc])); ch = (YS[:, yc] != Y0[:, yc])
        res["counts"][nm] = {"rows": int(len(Y0)), "rows_yaw_changed_any_step": int(ch.any(1).sum()), "rows_yaw_changed_step0": int(ch[:, 0].sum()),
                             "rows_step0_diff_gt_0.05rad": int((dy[:, 0] > 0.05).sum()), "rows_step0_diff_gt_0.5rad": int((dy[:, 0] > 0.5).sum()),
                             "step0_abs_diff_rad_median_of_changed": float(np.median(dy[ch[:, 0], 0])) if ch[:, 0].any() else 0.0}
        if ident["Y_bytes_equal"]:
            Yo = src["Y"].copy(); Yo[sel] = YS
            np.savez_compressed(f"{OUT}/{tag}/s4_{nm}_{kind}_s0.npz", X=src["X"], Y=Yo, yard=src["yard"], flight=src["flight"])
    json.dump(res, open(f"{OUT}/{tag}_merge.json", "w"), indent=1); print("S4_MERGE " + json.dumps(res), flush=True)


STREAM = "syn_002 syn_003 syn_004 syn_005 syn_009 syn_010 syn_011 syn_012 syn_013 syn_015 syn_016 syn_018 syn_019 syn_020 syn_021 syn_023 syn_024 syn_025 syn_027 syn_028 syn_029 syn_030 syn_031 syn_032 syn_033 syn_039 syn_040 syn_041 syn_042 syn_043 syn_044 syn_045 syn_046 syn_047 syn_048 syn_049 syn_051 syn_034 syn_035 syn_036 syn_037".split()   # v2
XSY = ["syn_034", "syn_035", "syn_036", "syn_037"]


def stream_ids(y):   # v2: h13_stream_pools / gate2_multi.yard_data filter and order
    gy = y + "_v4" if y in XSY else y; E = {r["id"]: r for r in json.load(open(f"{G}/{gy}/expert.json"))["flights"]}
    S = json.load(open(f"{G}/{gy}/starts.json"))["starts"]
    return gy, [m for m in S if m["split"] == "train" and E.get(m["id"], {}).get("outcome") == "success" and E[m["id"]].get("min_clearance_m", 0) >= 0.30]


def stream_one(args):   # v2: lead_expert_yard.fly_one's flight loop restated + step_hook; nothing written but the return value
    gy, yard, m = args
    import obs_relabel_z as oz, goal_expert_v4 as gv, lead_expert_yard as ge, visual_expert_syn as ve
    z = np.load(f"{G}/{gy}/tracks/{m['id']}.npz")
    r = ge.fly_one(dict(m, _build_only=True))                      # fresh cache, as the data flight (m has no _cache)
    if isinstance(r, dict): return {"id": m["id"], "error": str(r.get("error"))[:90]}
    ex, goals, cache = r
    x = np.r_[np.asarray(m["pos"], float), np.zeros(3), ge._yaw_quat(m["yaw"])]
    u_prev = ge.U0.copy(); XS, GS, PH, A4, AL = [], [], [], [], []; k_land = None
    for k in range(int(ge.MAX_S * ve.HZ_CTL)):
        u, gy_, yv4, ylos = step_hook(ex, x, oz, cache, k / ve.HZ_CTL)
        XS.append(x.copy()); GS.append(np.asarray(ex._guid, float)); PH.append(gv.PHASE_ID.get(ex.phase, 6)); A4.append(yv4); AL.append(ylos)
        if ex.landed and k_land is None: k_land = k
        if k_land is not None and (k - k_land) >= ge.HOLD_AFTER * ve.HZ_CTL: break
        x = oz.DYN.step(x, u_prev, u); u_prev = u
    XS, GS, PH = np.array(XS), np.array(GS), np.array(PH)
    eq = lambda a, b: bool(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes())
    return {"id": m["id"], "eqX": eq(XS, z["X"]), "eqG": eq(GS, z["G"]), "eqPH": eq(PH, z["PH"]), "A4": np.array(A4), "AL": np.array(AL), "n": len(XS), "n_stored": len(z["X"])}


def stream(OUT, NP):   # v2
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    PD = f"{OUT}/stream"; os.makedirs(PD, exist_ok=True); t0 = time.time()
    for y in [y for y in STREAM if only(y)]:
        gy, S = stream_ids(y); todo = [m for m in S if not os.path.exists(f"{PD}/{y}__{m['id']}.npz")]
        if not todo: continue
        with ProcessPoolExecutor(min(NP, len(todo)), mp_context=get_context("spawn"), initializer=lg.rl_winit, initargs=(y,)) as p:
            for r in p.map(stream_one, [(gy, y, m) for m in todo], chunksize=1):
                tmp = f"{PD}/{y}__{r['id']}.tmp.npz"; np.savez(tmp, **{k: np.asarray(v) for k, v in r.items() if k != "id"}); os.replace(tmp, f"{PD}/{y}__{r['id']}.npz")
        print(f"[s4s stream] {y}: {len(todo)} flights ({time.time() - t0:.0f}s)", flush=True)
    print(f"S4S_STREAM_DONE wall {time.time() - t0:.0f}s", flush=True)


def smerge(OUT):   # v2
    import gate0b_student as st
    yc = np.arange(K) * 5 + 3; R = {"yards": {}}
    for y in [y for y in STREAM if only(y)]:
        gy, S = stream_ids(y); g1 = {"flights": len(S), "eqX": 0, "eqG": 0, "eqPH": 0, "errors": 0}; ids, ns, L4, LL = [], [], [], []
        d = {"frames": 0, "los_step0_gt005": 0, "v4_step0_gt005": 0, "los_any": 0, "v4_any": 0, "los_step0_changed": 0, "v4_step0_changed": 0}; g3ok = True; med = {"los": [], "v4": []}
        for m in S:
            q = np.load(f"{OUT}/stream/{y}__{m['id']}.npz")
            if "error" in q.files: g1["errors"] += 1; continue
            for k in ("eqX", "eqG", "eqPH"): g1[k] += int(bool(q[k]))
            z = np.load(f"{G}/{gy}/tracks/{m['id']}.npz"); X, Gd, PH = z["X"], z["G"], z["PH"]; Y0 = st.labels(X, Gd, PH)
            ids.append(m["id"]); ns.append(len(X)); d["frames"] += len(X)
            for nm, A in (("los", q["AL"]), ("v4", q["A4"])):
                if len(A) != len(X): g3ok = False; continue
                G2 = Gd.copy(); G2[:, 3] = A; Y2 = st.labels(X, G2, PH)
                g3ok &= bool(np.array_equal(np.delete(Y2, yc, 1), np.delete(Y0, yc, 1)))
                dy = np.abs(st.wrap(Y2[:, yc] - Y0[:, yc])); ch = Y2[:, yc] != Y0[:, yc]
                d[f"{nm}_step0_gt005"] += int((dy[:, 0] > 0.05).sum()); d[f"{nm}_any"] += int(ch.any(1).sum()); d[f"{nm}_step0_changed"] += int(ch[:, 0].sum())
                if ch[:, 0].any(): med[nm].append(dy[ch[:, 0], 0])
                (LL if nm == "los" else L4).append(A.astype(np.float64))
        p1 = g1["errors"] == 0 and g1["eqX"] == g1["eqG"] == g1["eqPH"] == g1["flights"]
        for nm in ("los", "v4"):
            d[f"{nm}_step0_gt005_share"] = round(d[f"{nm}_step0_gt005"] / max(1, d["frames"]), 4)
            d[f"{nm}_step0_median_change_rad"] = round(float(np.median(np.concatenate(med[nm]))), 4) if med[nm] else 0.0
        R["yards"][y] = {"G1": p1, "G1_detail": g1, "G3": g3ok, "dose": d}
        if p1 and g3ok:
            np.savez_compressed(f"{OUT}/s4s_{y}.npz", ids=np.array(ids), n=np.array(ns, np.int64), g3_los=np.concatenate(LL), g3_v4=np.concatenate(L4))
        print(f"[s4s merge] {y} G1 {p1} G3 {g3ok} " + json.dumps(d), flush=True)
    Y = R["yards"].values(); f = sum(v["dose"]["frames"] for v in Y)
    R["total"] = {"yards": len(R["yards"]), "G1_pass": sum(v["G1"] for v in Y), "G3_pass": sum(v["G3"] for v in Y), "frames": f,
                  **{k: sum(v["dose"][k] for v in Y) for k in ("los_step0_gt005", "v4_step0_gt005", "los_any", "v4_any")}}
    for nm in ("los", "v4"): R["total"][f"{nm}_step0_gt005_share"] = round(R["total"][f"{nm}_step0_gt005"] / max(1, f), 4); R["total"][f"{nm}_any_share"] = round(R["total"][f"{nm}_any"] / max(1, f), 4)
    json.dump(R, open(f"{OUT}/s4s_merge.json", "w"), indent=1); print("S4S_MERGE " + json.dumps(R["total"]), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]; a = sys.argv[2:]
    if mode in ("dag", "rec"): run(mode, a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 8)
    elif mode == "merge": merge(a[0], a[1], a[2])
    elif mode == "stream": stream(a[0], int(a[1]) if len(a) > 1 else 8)   # v2
    elif mode == "smerge": smerge(a[0])   # v2
    else: raise SystemExit(f"unknown mode {mode}")
