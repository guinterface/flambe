"""Reviewer 1 via Lead 22:43 (a), (c): A2 of BODY s0 and LH s0 on the 400 new-yard d4 starts (8 yards x 50; eval_NY_<M>_<yard>_d4), with a2() copied unchanged from
research/01_docs/think_1127/door_in_view_v1.py b2f7883d l109-118 (Am17/Am20; land = goals.json door land_ned, t_contact and budget_s from the eval json, as make_gifs_v3.py l149).
Counts: BODY A2 and LH not; LH A2 and BODY not; both; neither. (c): LH s0 syn_208 g170 outcome, t_contact, and the collider group nearest to the contact position (triangle
centroids of recon/collider.glb with hitgroup_stream_v1.py's node-name groups; nearest centroid = an approximation of the touched object). CPU only.
usage (figs-sv; /g gate2, /nyd flambe_yards_f140/yards, /p pointing dir, /f F245 dir): python3 a2_pairs_v1.py"""
import glob, json, sys
import numpy as np
sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/p"); sys.path.insert(0, "/f"); import hitgroup_stream_v1 as hg
def a2(P, V, T, land, t_contact, budget):
    dh = np.linalg.norm(P[:, :2] - land[:2], axis=1); vh = np.linalg.norm(V[:, :2], axis=1); up = land[2] - P[:, 2]
    ok = (dh < 0.5) & (vh < 0.2) & (up <= 1.5)
    if t_contact is not None: ok &= T < t_contact
    run = 0
    for k in range(len(ok)):
        run = run + 1 if ok[k] else 0
        if run >= 10 and T[k - 9] <= budget - 3.0: return 1
    return 0
NY = "/g/newyard_score"; R = {}; per = {}
for d in sorted(glob.glob(f"{NY}/eval_NY_BODY_syn_2*_d4")):
    y = "_".join(d.split("_")[-3:-1]); land = np.asarray([g for g in json.load(open(f"/nyd/{y}/goals.json"))["goals"] if g["id"] == "door"][0]["land_ned"], float)
    for m in ("BODY", "LH"):
        J = json.load(open(f"{NY}/eval_NY_{m}_{y}_d4/eval_{y}.json")); F = J["flights"] if isinstance(J, dict) else J
        for r in F:
            t = np.load(f"{NY}/eval_NY_{m}_{y}_d4/tracks_{y}/{r['id']}.npz"); R[(m, y, r["id"])] = a2(t["P"], t["V"], t["T"], land, r.get("t_contact"), r["budget_s"])
keys = sorted({(y, i) for (_, y, i) in R}); assert all(("BODY", y, i) in R and ("LH", y, i) in R for y, i in keys)
c = {"starts": len(keys), "BODY_A2": sum(R[("BODY",) + k] for k in keys), "LH_A2": sum(R[("LH",) + k] for k in keys)}
c["BODY_not_LH"] = [f"{y} {i}" for y, i in keys if R[("BODY", y, i)] and not R[("LH", y, i)]]; c["LH_not_BODY"] = [f"{y} {i}" for y, i in keys if R[("LH", y, i)] and not R[("BODY", y, i)]]
c["both"] = sum(R[("BODY",) + k] and R[("LH",) + k] for k in keys); c["n_BODY_not_LH"] = len(c["BODY_not_LH"]); c["n_LH_not_BODY"] = len(c["LH_not_BODY"])
c["g170_syn_208"] = {"BODY_A2": R[("BODY", "syn_208", "g170")], "LH_A2": R[("LH", "syn_208", "g170")]}
J = json.load(open(f"{NY}/eval_NY_LH_syn_208_d4/eval_syn_208.json")); F = J["flights"] if isinstance(J, dict) else J; r = [x for x in F if x["id"] == "g170"][0]
t = np.load(f"{NY}/eval_NY_LH_syn_208_d4/tracks_syn_208/g170.npz"); kc = int(round(r["t_contact"] * 20)) if r.get("t_contact") is not None else len(t["P"]) - 1; pc = t["P"][min(kc, len(t["P"]) - 1)]
tris, pre = hg.load_glb_named("/nyd/syn_208/recon/collider.glb"); cen = tris.mean(1); j = int(np.argmin(np.linalg.norm(cen - pc, axis=1)))
c["LH_g170"] = {k: r.get(k) for k in ("outcome", "t_contact", "t_success", "closest_m", "min_clearance_m", "budget_s", "flown_s")}
c["LH_g170"].update({"contact_pos_ned": [round(float(v), 2) for v in pc], "nearest_collider_prefix": str(pre[j]), "nearest_group": hg.group(str(pre[j])), "nearest_centroid_dist_m": round(float(np.linalg.norm(cen[j] - pc)), 2)})
print(json.dumps(c))
