"""F272 (ledger; Lead 09:18): every new-yard scoring split by the F245 start class at step 0. New file, CPU, read-only on its inputs.
Models: LH, LH1, LH2, BODY, BODY1, BODY2 (eval_NY_<M>_<yard>_d4), LHF, BODYF (eval_NY_<M>_<yard>_d4_fix, the fixed-image arms), S4SB (S4s-BODY s0); yards syn_201-206, 208, 210
(the 400 d4 starts). Copies named *_lab_yield_*, *.partial_*, *smoke* are not read.
Start class (per start, the same for every model): door_seen_expert_v2.classify (fde2998f, unchanged) on the start state X[0] of the BODY track (= starts.json pos / yaw, zero velocity);
classes 0 in view, 1 behind, 2 out to the side, 3 out top/bottom, 4 occluded (F245 docstring). Checked: X[0] equal across models for the same start (counted).
Per model and class: n starts, A2 (a2() copied unchanged from a2_pairs_v1.py = door_in_view_v1.py b2f7883d l109-118; Am17/Am20), landings (score.py success), contacts (t_contact
not None); also per yard. Missing dirs / tracks are counted, never filled.
Writes <out>/f272_split_v1.json (per model x class, per model x yard x class, per start rows) and prints F272_DONE.
usage (figs-sv; /g gate2 ro, /nyd flambe_yards_f140/yards ro, /f F245 dir ro): python3 f272_split_v1.py <out dir>"""
import json, os, sys
import numpy as np
OUT = sys.argv[1]; NY = "/g/newyard_score"; YS = ["syn_201", "syn_202", "syn_203", "syn_204", "syn_205", "syn_206", "syn_208", "syn_210"]
MODELS = {"LH": "_d4", "LH1": "_d4", "LH2": "_d4", "BODY": "_d4", "BODY1": "_d4", "BODY2": "_d4", "LHF": "_d4_fix", "BODYF": "_d4_fix", "S4SB": "_d4"}
sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/f"); import door_seen_expert_v2 as f245
def a2(P, V, T, land, t_contact, budget):   # a2_pairs_v1.py l9-17, unchanged
    dh = np.linalg.norm(P[:, :2] - land[:2], axis=1); vh = np.linalg.norm(V[:, :2], axis=1); up = land[2] - P[:, 2]
    ok = (dh < 0.5) & (vh < 0.2) & (up <= 1.5)
    if t_contact is not None: ok &= T < t_contact
    run = 0
    for k in range(len(ok)):
        run = run + 1 if ok[k] else 0
        if run >= 10 and T[k - 9] <= budget - 3.0: return 1
    return 0
CLS = {0: "in view", 1: "behind", 2: "side", 3: "top/bottom", 4: "occluded"}
rows = []; miss = {"dirs": [], "tracks": 0}; x0_mismatch = 0
for y in YS:
    land = np.asarray([g for g in json.load(open(f"/nyd/{y}/goals.json"))["goals"] if g["id"] == "door"][0]["land_ned"], float)
    ctr, tris = f245.yard_geo(y); gr = f245.Grid(tris); cls = {}; x0s = {}
    for m, sfx in MODELS.items():
        d = f"{NY}/eval_NY_{m}_{y}{sfx}"
        if not os.path.exists(f"{d}/eval_{y}.json"): miss["dirs"].append(f"{m} {y}"); continue
        J = json.load(open(f"{d}/eval_{y}.json")); F = J["flights"] if isinstance(J, dict) else J
        for r in F:
            p = f"{d}/tracks_{y}/{r['id']}.npz"
            if not os.path.exists(p): miss["tracks"] += 1; A = None; x0 = None
            else:
                t = np.load(p); A = a2(t["P"], t["V"], t["T"], land, r.get("t_contact"), r["budget_s"]); x0 = t["X"][0].astype(float)
            if x0 is not None:
                if r["id"] in x0s and not np.allclose(x0s[r["id"]], x0, atol=1e-9): x0_mismatch += 1
                x0s.setdefault(r["id"], x0)
            rows.append({"model": m, "yard": y, "id": r["id"], "a2": A, "landing": int(bool(r.get("success"))), "contact": int(r.get("t_contact") is not None)})
    for i, x0 in x0s.items(): cls[i] = int(f245.classify(x0[None], ctr, gr)[0])
    for r in rows:
        if r["yard"] == y: r["cls"] = cls.get(r["id"])
def agg(rs):
    a = [r["a2"] for r in rs if r["a2"] is not None]
    return {"n": len(rs), "a2": int(sum(a)), "a2_n": len(a), "landings": sum(r["landing"] for r in rs), "contacts": sum(r["contact"] for r in rs)}
per = {m: {CLS[c]: agg([r for r in rows if r["model"] == m and r["cls"] == c]) for c in CLS} | {"all": agg([r for r in rows if r["model"] == m])} for m in MODELS}
pery = {m: {y: {CLS[c]: agg([r for r in rows if r["model"] == m and r["yard"] == y and r["cls"] == c]) for c in CLS} for y in YS} for m in MODELS}
starts = {}
for r in rows: starts.setdefault((r["yard"], r["id"]), r["cls"])
ncls = {CLS[c]: sum(1 for v in starts.values() if v == c) for c in CLS}
rep = {"models": list(MODELS), "yards": YS, "starts": len(starts), "start_class_counts": ncls, "x0_mismatch_across_models": x0_mismatch, "missing": miss,
       "per_model_class": per, "per_model_yard_class": pery, "rows": rows}
os.makedirs(OUT, exist_ok=True); json.dump(rep, open(f"{OUT}/f272_split_v1.json", "w"), indent=1, default=int)
print("F272_DONE " + json.dumps({"starts": len(starts), "start_class_counts": ncls, "x0_mismatch": x0_mismatch, "missing_dirs": len(miss["dirs"]), "missing_tracks": miss["tracks"], "rows": len(rows)}), flush=True)
