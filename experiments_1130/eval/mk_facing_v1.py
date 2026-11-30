"""Facing set files (Reviewer 1 FACING_SET_BAR.md 9f7bf0f7; Direction C187-C189; Lead 11:21 (c)). New file, CPU, writes only <out dir>; no flight.
1. F (facing): per new yard, a copy of gate2/<yard>/starts.json where ONLY 'yaw' changes, to the bearing from the start position to the door centre: atan2(face_E - E, face_N - N)
   (NED; door centre = goals.json door face_ned with z lowered by half the survey door height: z does not enter the yaw). Same ids, positions and every other field. -> <out>/<yard>/starts.json
   The launcher mounts it over /g2/<yard>/starts.json (bar: 'only the start heading changes').
2. Start classes on F (bar: before any flight): door_seen_expert_v2.classify (fde2998f, F272's classifier) at X0 = (pos, 0 velocity, yaw quaternion of the facing yaw) for the 400 d4 ids.
3. mix_ids_v1.json: per yard the 50 d4 ids (ids_n50_<yard>_d4.json) sorted by start number, rank r 0..49; M_d4 = r mod 4 == 3 (12 per yard, keep the d4 heading), M_face = the other 38;
   H = the facing starts whose line of sight from the start position is 'clear' in Reviewer 1's rc_start_rows.json (183ab041, rc_start.py 45073b2c); H' = every other label (goal house, vegetation, other). With the md5s of every input.
usage (figs-sv; /g2 gate2 ro, /yd synth_yards/yards ro, /f F245 dir ro, /sc score_1129 ro): python3 mk_facing_v1.py <out dir>"""
import hashlib, json, math, os, sys
import numpy as np
OUT = sys.argv[1]; YS = ["syn_201", "syn_202", "syn_203", "syn_204", "syn_205", "syn_206", "syn_208", "syn_210"]
sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/f"); import door_seen_expert_v2 as f245
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
def yq(yaw): return np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])   # x, y, z, w about NED z (as lead_expert_yard _yaw_quat)
RC = {(y, i): los for y, i, _, _, los in json.load(open("/sc/rc_start_rows.json"))}
rep = {"bar": "FACING_SET_BAR.md 9f7bf0f7", "inputs": {"rc_start_rows.json": md5("/sc/rc_start_rows.json")}, "yards": {}}; cls_rows = []
for y in YS:
    sp = f"/g2/{y}/starts.json"; S = json.load(open(sp)); D = [g for g in json.load(open(f"/yd/{y}/goals.json"))["goals"] if g["id"] == "door"][0]; fN, fE = D["face_ned"][0], D["face_ned"][1]
    ids = json.load(open(f"/g2/newyard_score/ids_n50_{y}_d4.json"))[y]; ctr, tris = f245.yard_geo(y); gr = f245.Grid(tris)
    old = {}
    for s in S["starts"]:
        old[s["id"]] = s["yaw"]; s["yaw"] = math.atan2(fE - s["pos"][1], fN - s["pos"][0])
    os.makedirs(f"{OUT}/{y}", exist_ok=True); txt = json.dumps(S, indent=1); open(f"{OUT}/{y}/starts.json", "w").write(txt)
    SD = {s["id"]: s for s in S["starts"]}
    for i in ids:
        s = SD[i]; x0 = np.r_[np.asarray(s["pos"], float), np.zeros(3), yq(s["yaw"])]; c = int(f245.classify(x0[None], ctr, gr)[0])
        cls_rows.append({"yard": y, "id": i, "yaw_face": round(s["yaw"], 6), "yaw_d4": round(old[i], 6), "f272_class_face": c, "los": RC.get((y, i))})
    order = sorted(ids, key=lambda q: int(q[1:])); mface = [q for r, q in enumerate(order) if r % 4 != 3]; md4 = [q for r, q in enumerate(order) if r % 4 == 3]
    rep["yards"][y] = {"starts_json_in": md5(sp), "starts_json_face": hashlib.md5(txt.encode()).hexdigest(), "ids_file": md5(f"/g2/newyard_score/ids_n50_{y}_d4.json"),
                       "M_face": mface, "M_d4": md4, "H_clear": sorted(q for q in ids if RC.get((y, q)) == "clear"), "Hp_blocked": sorted(q for q in ids if RC.get((y, q)) not in (None, "clear"))}
CLS = {0: "in view", 1: "behind", 2: "side", 3: "top/bottom", 4: "occluded"}
rep["F_start_class_counts"] = {CLS[c]: sum(1 for r in cls_rows if r["f272_class_face"] == c) for c in CLS}
rep["counts"] = {"F": len(cls_rows), "M_face": sum(len(v["M_face"]) for v in rep["yards"].values()), "M_d4": sum(len(v["M_d4"]) for v in rep["yards"].values()),
                 "H": sum(len(v["H_clear"]) for v in rep["yards"].values()), "Hp": sum(len(v["Hp_blocked"]) for v in rep["yards"].values()), "los_missing": sum(1 for r in cls_rows if r["los"] is None)}
rep["H_by_class"] = {CLS[c]: sum(1 for r in cls_rows if r["los"] == "clear" and r["f272_class_face"] == c) for c in CLS}
json.dump(rep, open(f"{OUT}/mix_ids_v1.json", "w"), indent=1); json.dump(cls_rows, open(f"{OUT}/facing_start_classes_v1.json", "w"), indent=1)
print("FACING_DONE " + json.dumps({"counts": rep["counts"], "F_start_class_counts": rep["F_start_class_counts"], "H_by_class": rep["H_by_class"], "mix_md5": md5(f"{OUT}/mix_ids_v1.json")}), flush=True)
