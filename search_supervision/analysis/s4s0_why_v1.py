"""S4S0_WHY (Direction C180 (a), Lead 09:32): from existing tracks only, does S4s-BODY s0 (S4SB) turn toward a hidden door less than BODY s0 ('the student lost its way of turning
to the door')? New file, CPU, read-only on its inputs. Models BODY (reference) and S4SB on the 400 new-yard d4 starts (eval_NY_<M>_<yard>_d4); measures per flight, paired by start.
Steps used: t 0 to the first of contact (T >= t_contact), the A2 hold's first step, or the track end (F270 cut, a2_first copied from pointing30_v1.py b5f1cb24).
Hidden step: the segment drone -> door centre hits the collider (F245 door_seen_expert_v2.py fde2998f yard_geo / Grid.hit, unchanged, as F270). Yaw = body +x horizontal direction
(f245.qmat); bearing = horizontal direction drone -> door centre; err = |wrap(yaw - bearing)|.
Measures (fixed before reading any of them):
  P30   F270 number of record: share of hidden steps with err <= 30 deg (flights with >= 10 hidden steps).
  TOW   turning toward the door: over hidden steps with |yaw rate| >= 0.1 rad/s (yaw rate = wrap(yaw[k+1] - yaw[k]) x 20), the share whose turn reduces err (err[k+1] < err[k]); chance 0.5.
        Flights with >= 20 such steps.
  COV   yaw coverage before the first sighting: distinct 30-deg yaw bins (of 12) visited from t 0 to the first F245 class-0 step (or the cut), and total |yaw turned| (rad) over the same span.
  SIGHT first sighting: F245 class 0 at any used step (yes / no) and its time.
Starts: all 400, and the hidden-door starts (F245 start class != 0 at X[0]) reported separately (the question's set). Paired: per start S4SB minus BODY, with counts of starts where
S4SB is lower / equal / higher, and the exact two-sided sign test p on the non-ties. Writes <out>/s4s0_why_v1.json; prints S4S0_WHY_DONE.
usage (figs-sv; /g2 gate2 ro, /nyd flambe_yards_f140/yards ro, /f F245 dir ro): python3 s4s0_why_v1.py <out dir> [workers]"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4
sys.argv = ["door_seen_expert_v2.py", OUT, str(NW)]; sys.path.insert(0, "/f"); import door_seen_expert_v2 as f245
NY = "/g2/newyard_score"; YS = "syn_201 syn_202 syn_203 syn_204 syn_205 syn_206 syn_208 syn_210".split(); MODELS = ["BODY", "S4SB"]


def a2_first(P, V, T, land, t_contact, budget):   # pointing30_v1.py b5f1cb24, unchanged
    dh = np.linalg.norm(P[:, :2] - land[:2], axis=1); vh = np.linalg.norm(V[:, :2], axis=1); up = land[2] - P[:, 2]
    ok = (dh < 0.5) & (vh < 0.2) & (up <= 1.5)
    if t_contact is not None: ok &= T < t_contact
    run = 0
    for k in range(len(ok)):
        run = run + 1 if ok[k] else 0
        if run >= 10 and T[k - 9] <= budget - 3.0: return k - 9
    return None


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def work(job):
    y, m = job; ctr, tris = f245.yard_geo(y); gr = f245.Grid(tris)
    land = np.asarray([q for q in json.load(open(f"/nyd/{y}/goals.json"))["goals"] if q["id"] == "door"][0]["land_ned"], float)
    d = f"{NY}/eval_NY_{m}_{y}_d4"; ev = {r["id"]: r for r in json.load(open(f"{d}/eval_{y}.json"))["flights"]}; rows = {}
    for i, r in ev.items():
        z = np.load(f"{d}/tracks_{y}/{i}.npz"); X = z["X"].astype(float); n = len(X); T = z["T"][:n].astype(float); P = z["P"][:n].astype(float); V = z["V"][:n].astype(float)
        tc = r.get("t_contact"); kc = int(np.searchsorted(T, tc)) if tc is not None else n; ka = a2_first(P, V, T, land, tc, r["budget_s"]); ke = min(n, kc, ka if ka is not None else n)
        R = f245.qmat(X[:ke, 6:10]); fx = R[:, :, 0]; yaw = np.arctan2(fx[:, 1], fx[:, 0]); dv = ctr[None, :2] - X[:ke, :2]; brg = np.arctan2(dv[:, 1], dv[:, 0]); err = np.abs(wrap(yaw - brg))
        hid = np.array([gr.hit(X[k, :3], ctr) is not None for k in range(ke)], bool)
        cls = np.asarray(f245.classify(X[:ke], ctr, gr)).astype(int) if ke else np.zeros(0, int); k0 = int(np.argmax(cls == 0)) if (cls == 0).any() else None
        c0 = int(f245.classify(X[:1], ctr, gr)[0])
        p30 = float((hid & (np.degrees(err) <= 30)).sum() / hid.sum()) if hid.sum() >= 10 else None
        yr = wrap(np.diff(yaw)) * 20.0 if ke > 1 else np.zeros(0); de = np.diff(err) if ke > 1 else np.zeros(0); sel = hid[:-1] & (np.abs(yr) >= 0.1) if ke > 1 else np.zeros(0, bool)
        tow = float((de[sel] < 0).mean()) if sel.sum() >= 20 else None
        span = k0 if k0 is not None else ke; yb = np.floor(((yaw[:span] + np.pi) % (2 * np.pi)) / (np.pi / 6)).astype(int) if span else np.zeros(0, int)
        rows[i] = {"start_cls": c0, "steps": int(ke), "hidden": int(hid.sum()), "p30": p30, "tow": tow, "tow_steps": int(sel.sum()), "cov_bins": int(len(set(yb.tolist()))),
                   "turned_rad": round(float(np.abs(wrap(np.diff(yaw[:span]))).sum()) if span > 1 else 0.0, 3), "sight": k0 is not None, "t_sight": None if k0 is None else round(float(T[k0]), 2),
                   "outcome": r.get("outcome")}
    return y, m, rows


def signp(lo, hi):   # exact two-sided sign test on non-ties
    n = lo + hi; k = min(lo, hi)
    if n == 0: return None
    return round(min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n), 5)


def paired(A, B, key, keep):
    ks = [k for k in keep if A[k][key] is not None and B[k][key] is not None]; dd = [float(B[k][key]) - float(A[k][key]) for k in ks]
    lo = sum(x < 0 for x in dd); hi = sum(x > 0 for x in dd)
    return {"n": len(ks), "BODY_mean": round(float(np.mean([float(A[k][key]) for k in ks])), 4) if ks else None, "S4SB_mean": round(float(np.mean([float(B[k][key]) for k in ks])), 4) if ks else None,
            "mean_diff_S4SB_minus_BODY": round(float(np.mean(dd)), 4) if dd else None, "S4SB_lower": lo, "equal": len(ks) - lo - hi, "S4SB_higher": hi, "sign_p": signp(lo, hi)}


if __name__ == "__main__":
    ALL = {m: {} for m in MODELS}
    with Pool(NW) as p:
        for y, m, rows in p.imap_unordered(work, [(y, m) for m in MODELS for y in YS]): ALL[m].update({f"{y}/{i}": r for i, r in rows.items()}); print("done", m, y, flush=True)
    A, B = ALL["BODY"], ALL["S4SB"]; keys = sorted(set(A) & set(B)); assert len(keys) == 400 and all(A[k]["start_cls"] == B[k]["start_cls"] for k in keys)
    sets = {"all": keys, "hidden_door_starts": [k for k in keys if A[k]["start_cls"] != 0]}
    rep = {"definition": __doc__.split("Measures")[1].split("Starts:")[0].strip(), "sets": {s: len(v) for s, v in sets.items()}, "paired": {}}
    for s, ks in sets.items():
        rep["paired"][s] = {key: paired(A, B, key, ks) for key in ("p30", "tow", "cov_bins", "turned_rad", "t_sight")}
        rep["paired"][s]["sight_yes"] = {"BODY": sum(A[k]["sight"] for k in ks), "S4SB": sum(B[k]["sight"] for k in ks), "BODY_only": sum(A[k]["sight"] and not B[k]["sight"] for k in ks),
                                         "S4SB_only": sum(B[k]["sight"] and not A[k]["sight"] for k in ks)}
    json.dump(rep | {"per_flight": ALL}, open(f"{OUT}/s4s0_why_v1.json", "w"), indent=1)
    print("S4S0_WHY_DONE " + json.dumps(rep["sets"]), flush=True)
