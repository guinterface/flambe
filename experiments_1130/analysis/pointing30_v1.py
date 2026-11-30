"""F270 (Lead 12:4x): the pointing number of record per Reviewer 1's SEARCH_TEACHER bar Amendment 3 965ef22d, as quoted by the Lead: 'per flight, over HIDDEN steps (segment
drone->door centre hits the collider, F245's first_hit/collider/door centre, ANY camera yaw), the share with |wrap(yaw - door bearing)| <= 30 deg. Steps run from t 0 to the first
of contact, A2 arrival step, or track end; flights with < 10 hidden steps are left out and counted. Report mean, median, n, n left out, and the split by occluder group.'
Implementation: F245 door_seen_expert_v2.py fde2998f imported unchanged (yard_geo door centre, Grid / first_hit with t0 0.2 m and tail 0.10 m, qmat); the triangle list with node
names from hitgroup_stream_v1.py 81614063 (checked equal to F245's) gives the occluder group of each hidden step (goal house / neighbour house / outbuilding / vegetation proxy /
other). Yaw = horizontal direction of body +x (= camera axis; the camera has no pitch) from X[6:10] (x,y,z,w); door bearing = horizontal bearing drone -> door centre.
Cut: steps k < kend, kend = min(first step with T >= t_contact (eval json), first step of the A2 hold (a2 of research/01_docs/think_1127/door_in_view_v1.py b2f7883d l109-118,
land = goals.json land_ned, budget = eval budget_s), track length).
Tracks: gate2/newyard_score/eval_NY_<M>_<yard>_d4/tracks_<yard>/<id>.npz for BODY (= F, reference), LH, LH1, LH2, BODY1, BODY2; 8 new yards x 50 d4 ids.
usage: python3 pointing30_v1.py <out dir> [workers]   (figs-sv; /g2 gate2 ro, /nyd flambe_yards_f140/yards ro, /f the F245 dir ro, /p this dir ro)"""
import collections, json, math, os, sys
import numpy as np
from multiprocessing import Pool
OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8
sys.argv = ["door_seen_expert_v2.py", OUT, str(NW)]; sys.path.insert(0, "/f"); sys.path.insert(0, "/p")
import door_seen_expert_v2 as f245; import hitgroup_stream_v1 as hg
NY = "/g2/newyard_score"; YS = "syn_201 syn_202 syn_203 syn_204 syn_205 syn_206 syn_208 syn_210".split(); MODELS = ["BODY", "LH", "LH1", "LH2", "BODY1", "BODY2"]
HALF = 30.0; MINH = 10

def a2_first(P, V, T, land, t_contact, budget):   # the a2() loop of door_in_view_v1.py l109-118, returning the hold's first index (None when A2 = 0)
    dh = np.linalg.norm(P[:, :2] - land[:2], axis=1); vh = np.linalg.norm(V[:, :2], axis=1); up = land[2] - P[:, 2]
    ok = (dh < 0.5) & (vh < 0.2) & (up <= 1.5)
    if t_contact is not None: ok &= T < t_contact
    run = 0
    for k in range(len(ok)):
        run = run + 1 if ok[k] else 0
        if run >= 10 and T[k - 9] <= budget - 3.0: return k - 9
    return None

def work(job):
    y, m = job; ctr, tris0 = f245.yard_geo(y); tris, pre = hg.load_glb_named(f"/nyd/{y}/recon/collider.glb"); assert len(tris) == len(tris0) and np.allclose(tris, tris0)
    gr = f245.Grid(tris); land = np.asarray([q for q in json.load(open(f"/nyd/{y}/goals.json"))["goals"] if q["id"] == "door"][0]["land_ned"], float)
    d = f"{NY}/eval_NY_{m}_{y}_d4"; ev = {r["id"]: r for r in json.load(open(f"{d}/eval_{y}.json"))["flights"]}; rows = {}
    for i, r in ev.items():
        z = np.load(f"{d}/tracks_{y}/{i}.npz"); X = z["X"].astype(float); n = len(X); T = z["T"][:n].astype(float); P = z["P"][:n].astype(float); V = z["V"][:n].astype(float)
        tc = r.get("t_contact"); kc = int(np.searchsorted(T, tc)) if tc is not None else n; ka = a2_first(P, V, T, land, tc, r["budget_s"]); kend = min(n, kc, ka if ka is not None else n)
        R = f245.qmat(X[:kend, 6:10]); fx = R[:, :, 0]; yaw = np.arctan2(fx[:, 1], fx[:, 0])                                      # body +x (camera axis) in NED, horizontal angle
        dv = ctr[None, :2] - X[:kend, :2]; brg = np.arctan2(dv[:, 1], dv[:, 0]); err = np.degrees(np.abs((yaw - brg + np.pi) % (2 * np.pi) - np.pi))
        hid = np.zeros(kend, bool); grp = np.full(kend, "", object)
        for k in range(kend):
            h = gr.hit(X[k, :3], ctr)
            if h is not None: hid[k] = True; grp[k] = hg.group(str(pre[h[1]]))
        pt = hid & (err <= HALF); G = {}
        for g in set(grp[hid]): sel = hid & (grp == g); G[g] = [int(sel.sum()), int((sel & pt).sum())]
        rows[i] = {"n_steps_used": int(kend), "cut": "contact" if kend == kc and tc is not None else ("A2" if ka is not None and kend == ka else "end"), "hidden": int(hid.sum()),
                   "hidden_pointing": int(pt.sum()), "share": (float(pt.sum() / hid.sum()) if hid.sum() else None), "by_group_hidden_pointing": G, "outcome": r.get("outcome")}
    json.dump(rows, open(f"{OUT}/p30_{m}_{y}.json", "w")); return y, m

def summ(rows):
    R = list(rows.values()); keep = [r for r in R if r["hidden"] >= MINH]; s = np.array([r["share"] for r in keep]); G = collections.defaultdict(lambda: [0, 0]); GF = collections.defaultdict(list)
    for r in keep:
        for g, (h, p) in r["by_group_hidden_pointing"].items(): G[g][0] += h; G[g][1] += p; GF[g].append(p / h)
    return {"flights": len(R), "n": len(keep), "n_left_out_lt10_hidden": len(R) - len(keep), "mean": round(float(s.mean()), 4) if len(s) else None, "median": round(float(np.median(s)), 4) if len(s) else None,
            "pooled_steps": round(sum(r["hidden_pointing"] for r in keep) / max(sum(r["hidden"] for r in keep), 1), 4), "hidden_steps": sum(r["hidden"] for r in keep),
            "by_group": {g: {"hidden_steps": h, "pointing_steps": p, "pooled_share": round(p / h, 4), "per_flight_mean_share": round(float(np.mean(GF[g])), 4), "flights_with_group": len(GF[g])} for g, (h, p) in sorted(G.items())},
            "cut_counts": dict(collections.Counter(r["cut"] for r in R))}

if __name__ == "__main__":
    jobs = [(y, m) for m in MODELS for y in YS if not os.path.exists(f"{OUT}/p30_{m}_{y}.json")]; print(f"jobs {len(jobs)}", flush=True)
    with Pool(NW) as p:
        for y, m in p.imap_unordered(work, jobs): print("done", m, y, flush=True)
    ALL = {m: {} for m in MODELS}
    for m in MODELS:
        for y in YS: ALL[m].update({f"{y}/{i}": r for i, r in json.load(open(f"{OUT}/p30_{m}_{y}.json")).items()})
    rep = {"definition": "SEARCH_TEACHER Amendment 3 965ef22d as quoted by the Lead 12:4x; half-angle 30 deg; min hidden steps 10", "models": {m: summ(ALL[m]) for m in MODELS}}
    json.dump(rep, open(f"{OUT}/pointing30_summary.json", "w"), indent=1); json.dump(ALL, open(f"{OUT}/pointing30_per_flight.json", "w"))
    print("POINTING30_DONE " + json.dumps({m: {k: v for k, v in s.items() if k in ("n", "n_left_out_lt10_hidden", "mean", "median")} for m, s in rep["models"].items()}), flush=True)
