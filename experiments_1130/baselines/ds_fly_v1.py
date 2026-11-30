"""DS flight harness v1: the true detect-then-search (DS_PORT_PLAN_v2.md; design BASELINE_DETSEARCH_1128.md 2ffe5a81; bar BASELINE_DETSEARCH_BAR.md a6866d2f). New file; imports
gate2_multi (the kt_gc file the launchers mount there: policy_frame, land, winit), lead_expert_yard, ds_detect_v1, ds_search_v1; none of them is edited. No learned policy.
Per control step (20 Hz) on one start:
  pose estimate p_hat: DS-oracle = true position; DS-drift = odometry, p_hat += (true velocity + bias) / 20, bias ~ N(0, 0.02) m/s per axis (z x 0.3), seeded by the start id
    (s10 DoorBelief rule); attitude from the true quaternion (IMU).
  every DET_EVERY steps: policy_frame (the students' 224 crop) -> ds_detect_v1.detect -> door box, house box. Door score >= DET_KEEP: ray = s10 crop_px_to_ray_body(u, v), range =
    ds_detect_v1.range_r2(h, FY); door point d = p_hat + R(q) ray range; EMA with BEL_EMA; n_det += 1. The F245 class of the true state is logged beside each detection (truth only).
  SEARCH phase (n_det < N_DET): ds_search_v1.Search gives v_des, yaw_des; z_set = start height; base controller goal_expert_v4 DirectGoalExpert._u (w_clip 0.4).
  EXPERT phase (from n_det >= N_DET; B-mod rung iii, the named privilege): land point L_hat = door estimate pulled back LAND_BACK m toward the drone along the horizontal line of sight,
    at the door estimate's height + LAND_DZ (the goals' land point below the door centre); target in the true frame = x_true + (L_hat - p_hat) (what the drone believes, relative to
    itself). The expert (lead_expert_yard.fly_one(_build_only) with the door goal rigidly moved so its land point = the target and its outward normal = the line of sight; the goal's
    own shape offsets kept, named) flies it with its own descent rule; rebuilt when the target moves > REPLAN_M. No pose for the moved goal: FALLBACK = base controller to the target
    xy at hover height, then the expert's descent ramp (V_DESCENT, w_clip 0.3) to the target height; counted.
Score: score.py score_track on the REAL door land point (as every student), budget 1.5 x the expert's time; KEEP_TRACKS saves T P V clr X, phase, n_det, det log.
Off-identity / sanity: DET_KEEP = 2 never hands over (pure search).
usage: python3 ds_fly_v1.py <gate2 dir> <yard> <ids json> <out dir> <arm: drift|oracle> [NP]   env: DS_CONFIG=<json> (parameters), EVAL_N"""
import json, math, os, sys, time, zlib
import numpy as np

CFG = dict(DET_EVERY=5, DET_KEEP=0.40, BEL_EMA=0.60, N_DET=3, LAND_BACK=1.0, LAND_DZ=None, REPLAN_M=0.5, SEARCH={})
if os.environ.get("DS_CONFIG"): CFG.update(json.load(open(os.environ["DS_CONFIG"])))
XP = np.r_[0.0, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]   # the oa_gates_v6 prime state
FX, FY, CX, CY, W, H = 462.956, 463.002, 323.076, 181.184, 640, 360   # door_seen_expert_v2 l17 (carl.json)
CAM = {"w": W, "h": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY}


def ray_body(u, v):   # s10 perception.crop_px_to_ray_body, same formula
    U = (u + 16.0) / 256.0 * W; V = (v + 16.0) / 256.0 * H; d = np.array([1.0, (U - CX) / FX, (V - CY) / FY]); return d / np.linalg.norm(d)


def moved_goals(goals_json, target, n_out):
    """the real door goal rigidly moved: land point -> target, outward normal -> n_out (horizontal); shape offsets (hover, face, points relative to land) kept"""
    import copy
    gj = copy.deepcopy(goals_json); d = [g for g in gj["goals"] if g["id"] == "door"][0]; L0 = np.asarray(d["land_ned"], float); n0 = np.asarray(d["normal_ned"], float)
    a = math.atan2(n_out[1], n_out[0]) - math.atan2(n0[1], n0[0]); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    mv = lambda p: (np.asarray(target, float) + R @ (np.asarray(p, float) - L0)).tolist()
    for k in ("face_ned", "hover_ned", "land_ned", "standoff_ned", "center_ned"):
        if k in d: d[k] = mv(d[k])
    d["normal_ned"] = (R @ n0).tolist(); d["points_ned"] = [mv(p) for p in d.get("points_ned", [])]; return gj


def fly_one(args):
    G, yard, s, arm, det_fn, frame_fn = args
    import obs_relabel_z as oz, goal_expert_v4 as gv, visual_expert_syn as ve, lead_expert_yard as ge, gate2_multi as g2, ds_search_v1 as dsr
    from score import score_track, clearance_fn
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, "/fz"); import door_seen_expert_v2 as f245
    import ds_detect_v1 as dd
    det_fn = det_fn or (lambda ims: dd.detect(ims)); frame_fn = frame_fn or g2.policy_frame
    GJ = json.load(open(f"/workspace/synth_yards/yards/{yard}/goals.json")); D0 = [g for g in GJ["goals"] if g["id"] == "door"][0]
    dz = CFG["LAND_DZ"] if CFG["LAND_DZ"] is not None else float(np.asarray(D0["land_ned"])[2] - np.mean(np.asarray(D0["points_ned"], float)[:, 2]))   # shape offset, named
    ctr, tris = f245.yard_geo(yard); fgr = f245.Grid(tris)
    oz.DYN.step(XP, ge.U0, ge.U0)   # per-flight prime (IRK warm start, F271 lesson)
    x = np.r_[np.asarray(s["pos"], float), np.zeros(3), ge._yaw_quat(s["yaw"])]; u_prev = ge.U0.copy()
    budget = 1.5 * s["t_expert_s"]; N = int(round(budget * 20))
    rng = np.random.default_rng(zlib.crc32(f"ds_{yard}_{s['id']}".encode())); bias = rng.normal(0, 0.02, 3); bias[2] *= 0.3
    p_hat = x[:3].copy(); z_hold = float(x[2]); ctl = gv.DirectGoalExpert.__new__(gv.DirectGoalExpert); ctl.prev_oz = 0.0
    S = dsr.Search(CAM, **CFG["SEARCH"]); door = None; n_det = 0; phase = "SEARCH"; ex = None; cache = {}; tgt = None; fb = None; k_land = None; nfb = 0; nre = 0
    P, V, T, LX, PH, DL = [x[:3].copy()], [x[3:6].copy()], [0.0], [], [], []
    for k in range(N):
        q = x[6:10]; Rm = Rotation.from_quat(q).as_matrix(); yaw = float(ve.yaw_of(q)); house = None
        if k % CFG["DET_EVERY"] == 0:
            img = np.asarray(frame_fn(yard, x)).transpose(1, 2, 0).astype(np.uint8); r = det_fn([img])[0]; house = r["house"]; ds_ = r["door"]
            cl = int(f245.classify(x[None], ctr, fgr)[0])
            fire = ds_[0] >= CFG["DET_KEEP"]
            if fire:
                pw = p_hat + Rm @ (ray_body(ds_[1], ds_[2]) * dd.range_r2(ds_[4], FY)); door = pw if door is None else door + CFG["BEL_EMA"] * (pw - door); n_det += 1
            DL.append([k, round(ds_[0], 4), int(fire), cl, round(house[0], 4)])
        if phase == "SEARCH" and n_det >= CFG["N_DET"]: phase = "EXPERT"
        if phase == "EXPERT" and door is not None:
            los = p_hat[:2] - door[:2]; n_out = los / (np.linalg.norm(los) + 1e-9)
            L_hat = np.r_[door[:2] + CFG["LAND_BACK"] * n_out, door[2] + dz]; t_new = x[:3] + (L_hat - p_hat)
            if tgt is None or np.linalg.norm(t_new - tgt) > CFG["REPLAN_M"]:
                tgt = t_new; nre += 1; mg = moved_goals(GJ, tgt, np.r_[n_out, 0.0]); ge_json = ge.json
                class J:
                    @staticmethod
                    def load(f, *a, **kw):
                        d_ = json.load(f, *a, **kw); return mg if getattr(f, "name", "").endswith(f"{yard}/goals.json") else d_
                    def __getattr__(self, n): return getattr(json, n)
                ge.json = J()
                try: b = ge.fly_one(dict(id=s["id"], split="test", pos=x[:3].tolist(), yaw=yaw, _build_only=True, _cache={}))
                except Exception: b = {"error": "build"}
                ge.json = ge_json
                if isinstance(b, dict) or b[0].pose is None: ex = None; fb = fb or {"z": float(x[2])}; nfb += 1
                else: ex, _, cache = b; fb = None
        if phase == "SEARCH":
            v_des, yaw_des, sst = S.step(k, p_hat, yaw, house); u, _ = gv.DirectGoalExpert._u(ctl, x[0:3], x[3:6], q, v_des, z_hold, yaw_des); PH.append(0)
        elif ex is not None:
            oz.dv.maybe_replan(ex, x, cache); u = ex.decide(k / 20, x.copy()); PH.append(1)
            if ex.landed and k_land is None: k_land = k
        else:   # fallback
            hz = tgt[2] - 0.7; dxy = tgt[:2] - x[:2]
            if fb.get("desc") is None and np.linalg.norm(dxy) < 0.4 and np.linalg.norm(x[3:5]) < 0.2: fb["desc"] = float(x[2])
            if fb.get("desc") is None: u, _ = gv.DirectGoalExpert._u(ctl, x[0:3], x[3:6], q, np.clip(0.8 * dxy, -1.0, 1.0), hz, yaw)
            else: fb["desc"] = min(float(tgt[2]), fb["desc"] + ve.V_DESCENT / 20.0); u, _ = gv.DirectGoalExpert._u(ctl, x[0:3], x[3:6], q, np.clip(0.8 * dxy, -0.3, 0.3), fb["desc"], yaw, w_clip=0.3)
            PH.append(2)
        if k_land is not None and (k - k_land) >= ge.HOLD_AFTER * 20: break
        LX.append(x.copy()); xn = oz.DYN.step(x, u_prev, u); u_prev = u
        p_hat = xn[:3].copy() if arm == "oracle" else p_hat + (xn[3:6] + bias) / 20.0
        x = xn; P.append(x[:3].copy()); V.append(x[3:6].copy()); T.append((k + 1) / 20)
    P, V, T = np.array(P), np.array(V), np.array(T); clr = clearance_fn(yard)(P); L = np.asarray(D0["land_ned"], float); r = score_track(T, P, V, L, clr, budget)
    dl = np.array(DL).reshape(-1, 5)
    r.update({"id": s["id"], "yard": yard, "split": s["split"], "arm": arm, "n_det": n_det, "handover_k": int(np.argmax(np.array(PH) > 0)) if any(p > 0 for p in PH) else None,
              "fallbacks": nfb, "replans": nre, "det_steps": int(len(dl)), "false_fires": int(((dl[:, 2] == 1) & (dl[:, 3] != 0)).sum()) if len(dl) else 0,
              "first_class0_k": int(dl[dl[:, 3] == 0][0, 0]) if len(dl) and (dl[:, 3] == 0).any() else None, "limits": "B-mod rung iii expert controller after detection; range R2 nominal 2 m; one run"})
    if os.environ.get("KEEP_TRACKS") == "1":
        td = f"{os.environ['EVAL_OUT']}/tracks_{yard}"; os.makedirs(td, exist_ok=True)
        np.savez_compressed(f"{td}/{s['id']}.npz", T=T, P=P, V=V, clr=clr, X=np.array(LX), PH=np.array(PH, np.uint8), DL=dl)
    return r


def winit(yard):   # as lead_g2_dagger rl_winit (YARD read at import of lead_expert_yard), without the relabel phase seed
    os.environ["YARD"] = yard
    import lead_expert_yard as ge, obs_relabel_z as oz, score
    assert ge.YARD == yard; oz.YARD = yard; oz.init_worker(); score.SY = "/workspace/synth_yards"


def _fly(a): return fly_one(a + (None, None))


def evaluate(G, yard, IDS, OUT, arm, NP):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    E = {r["id"]: r for r in json.load(open(f"{G}/{yard}/expert.json"))["flights"]}; want = json.load(open(IDS))[yard]
    S = [dict(s, t_expert_s=E[s["id"]]["t_landed_s"]) for s in json.load(open(f"{G}/{yard}/starts.json"))["starts"] if s["id"] in want and E.get(s["id"], {}).get("outcome") == "success"]
    assert len(S) == len(want), f"{yard}: {len(S)} of {len(want)} ids found"
    if os.environ.get("EVAL_N"): S = S[:int(os.environ["EVAL_N"])]
    os.environ["EVAL_OUT"] = OUT; os.makedirs(OUT, exist_ok=True); t0 = time.time()
    with ProcessPoolExecutor(NP, mp_context=get_context("spawn"), initializer=winit, initargs=(yard,)) as p:
        res = list(p.map(_fly, [(G, yard, s, arm) for s in S], chunksize=1))
    json.dump({"yard": yard, "arm": arm, "config": CFG, "flights": res}, open(f"{OUT}/eval_{yard}.json", "w"), default=float)
    k = {o: sum(r["outcome"] == o for r in res) for o in ("success", "contact", "overshoot", "timeout")}
    print(f"DS_EVAL {yard} {arm}: {len(res)} starts {k} handovers {sum(r['handover_k'] is not None for r in res)} fallbacks {sum(r['fallbacks'] for r in res)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; evaluate(a[0], a[1], a[2], a[3], a[4], int(a[5]) if len(a) > 5 else 8)
