"""v6 (Lead 02:53 / Reviewer 1; made by mk_gates_v6.py from oa_gates_v5.py 9b719580): one fixed integrator step (hover state XP, U0 -> U0) before every flight, so the
acados IRK warm start no longer carries over from the previous flight (the G2 step-1 failures on syn_003 / 005 / 010). Nothing else changed. v5 docstring:
v5 (F278, worker 11-29 22:0x; made by mk_gates_v5.py from oa_gates_v4.py 92f4f878): the W0 (mode window, 300 s cap, train starts) teacher tracks are kept in
/out/w0_tracks/<id>.npz (with KNOWN) and their results in /out/w0_results.json (the (3)+A stream data); nothing else changed. v4 docstring:
v4 (Amendment 3 590e9ecb, worker 11-29 19:4x; made by mk_gates_v4.py from oa_gates_v3.py fea97d3b): G2 per Amendment 3 option (c): the moved door on a
plannable wall (180, 90, 270 deg candidates snapped onto house_rect_ned; none plannable -> G2 not testable on this yard); G2 gates X, G, the per-step trained targets
(gate0b_student.py l41 row) and the masked concept targets (KNOWN-masked door direction + distance; visible + depth kept) byte-equal before the earlier first sighting;
raw PH and KNOWN reported, not gated. Limit named on every line: K=20 label chunk (labels at k0-19..k0-1 hold post-sighting guidance; share reported). G3 goes only to
g3_<yard>.json and is never printed. YARD_DIRS maps the gate2 dir of starts.json. v3 docstring:
v3 (Direction C148: the teacher's DATA flights capped at OA_MAX_S = 300 s; test side byte-unchanged): G2 and G3 only (G1 comes from the v2 runs). The cap is a new switch in THIS
file: lead_expert_yard.MAX_S (terra/flambe_eval/lead_expert_yard.py e0eb6969 l31, read by fly_one l268 / l278) is set to OA_MAX_S in this process for the teacher runs (window, moved,
once) and restored to 120 s for the unwrapped expert baseline it compares with; no file is edited; /g2 is mounted read-only, so no test-side expert.json / starts.json can change.
Every output line names the cap. v2 docstring:
v2 (worker 11-29 17:0x): uses oa_expert_v3.py (frontier fix + target commitment); recover_one reads its takeover state from tracks_s0/<yard>/<id>.npz (XTK) for the ids that
have recover_s0/<yard>__<id>.npz (v1 looked in recover_s0/<yard>/ and found none). v1 docstring:
F271 gates G1 / G2 / G3 on one yard for oa_expert_v1.py (Reviewer 1 bar 47f9e8e0 as quoted by the Lead 13:4x). CPU only; writes only <out json> and /out/tracks (scratch).
G1 stream path: ALL_SEEN=1 lead_expert_yard.fly_one (stream data expert, as rl_winit installs it) on EVERY start of the yard vs the unwrapped fly_one: all track arrays (T P V clr X G PH)
   and all result fields except wall_s equal.
G1 DAgger path: ALL_SEEN=1 relabel_one (lead_g2_dagger_78v13o.py l654-682) on this yard's flights of the 2 round-1 runs (r78/round1/s0/fly, f82/n16_v1/s0/fly), first NREL flights
   each: idx and Y bit-equal; recover_one (l722) on the same runs' takeover files of this yard: rows bit-equal.
G2 no-leak: the teacher's door moved to the opposite wall (door goal rotated 180 deg about goals house_center_ned in x,y: points 2c - p, normal -n; z unchanged), in the teacher's input
   only (fly_one's goals.json read and the F245 door centre). For each train start, mode window: X, G, PH of steps k < min(first sighting original, first sighting moved) must be
   byte-equal; flights with the door in view at k 0 have nothing to compare and are counted.
G3: modes window and once on the train starts: outcomes / landed vs the unwrapped expert (bar: success >= 50% of the current expert's), first-sighting time, search-step share.
usage: python3 oa_gates_v1.py <yard> <out json> [NREL]   (mounts as pilot_timing_v1.py + /n this dir)"""
import copy, json, os, sys, time
import numpy as np
Y, OUT = sys.argv[1], sys.argv[2]; NREL = int(sys.argv[3]) if len(sys.argv) > 3 else 10; CAP = float(os.environ.get("OA_MAX_S", "300"))
GD = dict(p.split(":") for p in os.environ.get("YARD_DIRS", "").split(",") if p).get(Y, Y); OUT3 = os.path.join(os.path.dirname(OUT), f"g3_{Y}.json"); LIM = "limit: K=20 label chunk"   # v4
sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/fz"); sys.path.insert(0, "/n"); sys.path.insert(0, "/s")
import door_seen_expert_v2 as f245, lead_g2_dagger as lg
lg.rl_winit(Y); import lead_expert_yard as ge, goal_expert_v4 as gv, oa_expert_v3 as oa
S = json.load(open(f"/g2/{GD}/starts.json"))["starts"]; TR = [m for m in S if m["split"] == "train"]
if os.environ.get("OA_N"): S = S[:int(os.environ["OA_N"])]; TR = [m for m in S if m["split"] == "train"]   # smoke only
rep = {"yard": Y, "gate2_dir": GD, "starts": len(S), "train": len(TR), "limit": LIM}
GJ = json.load(open(f"/workspace/synth_yards/yards/{Y}/goals.json"))

class JShim:   # G2: fly_one's json.load of goals.json returns the moved-door goals; everything else unchanged
    moved = None
    @staticmethod
    def load(f, *a, **k):
        d = json.load(f, *a, **k)
        return JShim.moved if (JShim.moved is not None and getattr(f, "name", "").endswith(f"{Y}/goals.json")) else d
    def __getattr__(self, n): return getattr(json, n)
ge.json = JShim()

SAVEW = None   # v5
import obs_relabel_z as _OZ; XP = np.r_[0.0, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]   # v6: fixed prime state
def flyall(starts, track_first=False):
    R = {}
    for m in starts:
        _OZ.DYN.step(XP, ge.U0, ge.U0)   # v6: deterministic IRK warm start before every flight
        n0 = len(oa.stats().get("first_seen_k", [])); oa.pop_known(); t0 = time.time(); r = ge.fly_one(dict(m)); w = time.time() - t0
        p = f"/out/tracks/{m['id']}.npz"; z = dict(np.load(p)) if os.path.exists(p) and not (isinstance(r, dict) and "error" in r) else {}
        if os.path.exists(p): os.remove(p)
        fs = oa.stats().get("first_seen_k", []); kn = oa.pop_known()
        if z and len(kn): z["KNOWN"] = kn[:len(z["X"])]   # teacher-known flag per frame (decide() calls = track steps)
        if SAVEW and z: np.savez_compressed(f"{SAVEW}/{m['id']}.npz", **z)   # v5: keep the W0 track
        R[m["id"]] = (r, z, w, fs[n0] if len(fs) > n0 else None)
    return R

def same(a, b):
    ra, za = a[0], {k: v for k, v in a[1].items() if k != "KNOWN"}; rb, zb = b[0], {k: v for k, v in b[1].items() if k != "KNOWN"}   # KNOWN = the wrapper's extra flag, not a track array
    return set(za) == set(zb) and all(np.array_equal(za[k], zb[k]) for k in za) and {k: v for k, v in ra.items() if k != "wall_s"} == {k: v for k, v in rb.items() if k != "wall_s"}

oa.uninstall(); ge.MAX_S = 120.0; t0 = time.time(); B = flyall(TR); rep["baseline_wall_s"] = round(time.time() - t0, 1); rep["cap_teacher_s"] = CAP; rep["cap_baseline_s"] = 120.0   # v3: baseline = current expert, 120 s
c = np.asarray(GJ["house_center_ned"], float); RECT = json.load(open(f"/workspace/synth_yards/yards/{Y}/survey.json"))["house_rect_ned"][:4]   # v4: x0 x1 y0 y1
D0 = [g for g in GJ["goals"] if g["id"] == "door"][0]; F0 = np.asarray(D0["face_ned"], float); N0 = np.asarray(D0["normal_ned"], float)
def cand(deg):   # v4: door rotated deg about c, face snapped onto that wall of house_rect_ned (axis-aligned normal), every point rigidly moved with the face
    a = np.radians(deg); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); n = R @ N0
    f = np.r_[c[:2], F0[2]] + R @ (F0 - np.r_[c[:2], F0[2]]); ax = int(np.argmax(np.abs(n[:2])))
    if abs(abs(n[ax]) - 1) > 1e-6: return None, "normal not axis-aligned"
    f[ax] = RECT[2 * ax + (1 if n[ax] > 0 else 0)]; lo_, hi_ = RECT[2 * (1 - ax)] + 1.0, RECT[2 * (1 - ax) + 1] - 1.0; f[1 - ax] = float(np.clip(f[1 - ax], lo_, hi_))
    mv_ = copy.deepcopy(GJ); d_ = [g for g in mv_["goals"] if g["id"] == "door"][0]; mvp = lambda p: (f + R @ (np.asarray(p, float) - F0)).tolist()
    for kk in ("face_ned", "hover_ned", "land_ned", "standoff_ned", "center_ned"): d_[kk] = mvp(d_[kk])
    d_["normal_ned"] = (R @ N0).tolist(); d_["points_ned"] = [mvp(p) for p in d_["points_ned"]]; return (mv_, d_), "ok"
mv = d = None; tried = []
for deg in (180, 90, 270):
    cd, why = cand(deg)
    if cd is None: tried.append({"deg": deg, "plannable": False, "why": why}); continue
    JShim.moved = cd[0]; ge.MAX_S = CAP
    try: rb = ge.fly_one(dict(TR[0], _build_only=True)); ok_ = not isinstance(rb, dict) and rb[0].pose is not None; why = "ok" if ok_ else (rb.get("error", "no pose") if isinstance(rb, dict) else "no pose")
    except Exception as e: ok_ = False; why = f"{type(e).__name__}: {e}"[:120]
    JShim.moved = None; tried.append({"deg": deg, "plannable": bool(ok_), "why": why, "face_ned": [round(v, 3) for v in cd[1]["face_ned"]]})
    if ok_: mv, d = cd; break
rep["G2_moved_door"] = {"tried": tried, "used_deg": next((t["deg"] for t in tried if t["plannable"]), None), "orig_face_ned": [round(v, 3) for v in F0]}
sys.path.insert(0, "/workspace/terra/s10"); import make_labels as mk, gate0b_student as st0; from scipy.spatial.transform import Rotation as _Rot
assert (mk.RH, mk.RW) == (9, 16); _TR = mk.Truth(Y, D0); _LANDP = np.asarray(D0["land_ned"], float)   # v4: as gate2_multi.land (real goals.json door)
def ctgt(x):   # v4: s4scm trainer concept_frame l363-374, label part only (no image); real door
    x = np.asarray(x, float); dd, cls = _TR.cast(x[:3], x[6:10]); v = _LANDP - x[:3]; dist = float(np.linalg.norm(v)); u = _Rot.from_quat(x[6:10]).as_matrix().T @ (v / max(dist, 1e-6))
    dep = np.asarray(dd, np.float32)[:9].reshape(3, 3, 4, 4).mean((1, 3)).ravel() / 20.0
    return np.r_[u, min(1.0, np.log1p(dist) / np.log1p(40.0)), float((np.asarray(cls) == 3).any()), dep].astype(np.float32)
def trow(z, km):   # v4: gate0b_student.py l41 per-step target row (before the K chunk stacking)
    X, G, PH = z["X"][:km], z["G"][:km], z["PH"][:km]; return np.c_[G[:, 0], G[:, 1], G[:, 2] - X[:, 2], st0.wrap(G[:, 3] - st0.yaw_of(X[:, 6:10])), (PH == 2).astype(float)]
SAVEW = "/out/w0_tracks"; os.makedirs(SAVEW, exist_ok=True)   # v5
ge.MAX_S = CAP; oa.install(Y, mem="window"); W0 = flyall(TR); oa.uninstall()
SAVEW = None; json.dump({i: {"result": w[0], "first_seen_k": w[3], "wall_s": round(w[2], 2)} for i, w in W0.items()}, open("/out/w0_results.json", "w"), default=str)   # v5
W1 = None
if mv is not None: JShim.moved = mv; oa.install(Y, mem="window", door_override=d); W1 = flyall(TR); oa.uninstall(); JShim.moved = None   # still at CAP; v4: only if a plannable wall
g2 = {"cap_s": CAP, "limit": LIM, "testable": W1 is not None, "compared": 0, "equal": 0, "nothing_to_compare_k0": 0, "steps_compared": 0, "unequal_ids": [], "first_diff": {},
      "raw_PH_equal": 0, "KNOWN_equal": 0, "concept_s": 0.0}   # v4
for i in (W0 if W1 is not None else {}):
    k0, k1 = W0[i][3], W1[i][3]; z0, z1 = W0[i][1], W1[i][1]; n = min(len(z0.get("X", [])), len(z1.get("X", [])))
    km = min(x for x in (k0, k1, n) if x is not None)
    if km == 0: g2["nothing_to_compare_k0"] += 1; continue
    t0 = time.time(); c0 = np.array([ctgt(x) for x in z0["X"][:km]]); c1 = np.array([ctgt(x) for x in z1["X"][:km]]); g2["concept_s"] += time.time() - t0
    kn0 = np.asarray(z0.get("KNOWN", np.zeros(km)))[:km].astype(np.float32); kn1 = np.asarray(z1.get("KNOWN", np.zeros(km)))[:km].astype(np.float32); c0[:, :4] *= kn0[:, None]; c1[:, :4] *= kn1[:, None]
    A = {"X": (z0["X"][:km], z1["X"][:km]), "G": (z0["G"][:km], z1["G"][:km]), "target_row": (trow(z0, km), trow(z1, km)), "concept_masked": (c0, c1)}
    bad = [a for a, (p, q) in A.items() if not np.array_equal(p, q)]; ok = not bad; g2["compared"] += 1; g2["equal"] += int(ok); g2["steps_compared"] += int(km)
    g2["raw_PH_equal"] += int(np.array_equal(z0["PH"][:km], z1["PH"][:km])); g2["KNOWN_equal"] += int(np.array_equal(kn0, kn1))
    if not ok:
        g2["unequal_ids"].append(i)
        if len(g2["first_diff"]) < 10: g2["first_diff"][i] = {a: int(np.flatnonzero(np.any((A[a][0] != A[a][1]).reshape(km, -1), axis=1))[0]) for a in bad}
g2["pass"] = (g2["equal"] == g2["compared"]) if W1 is not None else None; g2["concept_s"] = round(g2["concept_s"], 1); rep["G2_noleak"] = g2
kk_ = [(w[3], len(w[1].get("X", []))) for w in W0.values() if w[3] is not None and w[1]]   # v4: K=20 band share (window teacher frames at k0-19..k0-1 / all window frames)
rep["k20_band"] = {"frames_in_band": int(sum(min(k0_, 19) for k0_, _ in kk_)), "frames_all": int(sum(len(w[1].get("X", [])) for w in W0.values() if w[1])), "limit": LIM}
rep["k20_band"]["share"] = round(rep["k20_band"]["frames_in_band"] / max(1, rep["k20_band"]["frames_all"]), 4)
json.dump(rep, open(OUT, "w"), indent=1, default=str); print("F271_GATES_G2 " + json.dumps(rep, default=str), flush=True)   # v4: G2 file written before G3 runs; no G3 in it
rep3 = {"yard": Y, "cap_s": CAP, "limit": LIM}
for mem, W in (("window", W0), ("once", None)):
    if W is None: oa.install(Y, mem="once"); W = flyall(TR); st = oa.stats(); oa.uninstall()
    else: st = None
    oc = {}; fsk = [w[3] for w in W.values() if w[3] is not None]
    for r, *_ in W.values(): o = r.get("outcome", "error") if isinstance(r, dict) else "?"; oc[o] = oc.get(o, 0) + 1
    bs = sum(1 for i in W if B[i][0].get("outcome") == "success"); ts = oc.get("success", 0)
    rep3[f"G3_{mem}"] = {"cap_s": CAP, "outcomes": oc, "success": ts, "baseline_success_train": bs, "ratio": round(ts / max(bs, 1), 3), "pass_ge_0p5": ts >= 0.5 * bs,
                        "never_seen": sum(1 for w in W.values() if w[3] is None), "first_seen_t_s_median": round(float(np.median(fsk)) / 20, 2) if fsk else None,
                        "wall_s_per_flight": round(float(np.mean([w[2] for w in W.values()])), 3), "baseline_wall_s_per_flight": round(float(np.mean([B[i][2] for i in W])), 3)}
json.dump(rep3, open(OUT3, "w"), indent=1, default=str); print("F271_G3_WRITTEN " + OUT3, flush=True)   # v4: G3 values never printed
