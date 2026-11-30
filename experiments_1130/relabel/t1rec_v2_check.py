"""Reviewer 1 condition (Lead 08:54): T1-recover with oa_regen_v2.py on syn_002 (the 10 r78 takeovers of the v1 T1 run), ALL_SEEN, primed after build, vs the v1 T1 reference arrays
(test_v1/syn_002/rec_ref/<yard>__<id>.npz = primed lead_g2_dagger recover_one, which v1's recover_oa_one matched bit for bit). Two v2 paths: PD=None (as T1) and PD=<dir> (the
parts path v2 changed: npz + row json). New file. usage: python3 t1rec_v2_check.py <tracks dir> <ref dir> <out dir>"""
import json, os, sys
import numpy as np
TD, REF, OUT = sys.argv[1:4]
sys.path.insert(0, "/n"); import oa_regen_v2 as r
r.winit("syn_002", mem=None); import lead_g2_dagger as lg, lead_expert_yard as ge, oa_expert_v4 as o4
ge.MAX_S = 120.0; y = "syn_002"
ids = [f[len(y) + 2:-4] for f in sorted(os.listdir(REF)) if f.endswith(".npz")]
res = {"ids": len(ids), "pdnone_equal": 0, "pd_equal": 0, "pd_json_rows": 0, "unequal": []}
os.makedirs(f"{OUT}/pd", exist_ok=True)
for i in ids:
    za = np.load(f"{REF}/{y}__{i}.npz")
    o4.install(y, mem="window", all_seen=True); b = r.recover_oa_one((TD, y, i, None)); o4.uninstall()
    e1 = "error" not in b and all(np.array_equal(za[k], b["_arr"][k]) for k in ("X", "G", "PH"))
    o4.install(y, mem="window", all_seen=True); c = r.recover_oa_one((TD, y, i, f"{OUT}/pd")); o4.uninstall()
    zc = np.load(f"{OUT}/pd/{y}__{i}.npz"); e2 = "error" not in c and all(np.array_equal(za[k], zc[k]) for k in ("X", "G", "PH"))
    res["pd_json_rows"] += int(os.path.exists(f"{OUT}/pd/{y}__{i}.json")); res["pdnone_equal"] += int(e1); res["pd_equal"] += int(e2)
    if not (e1 and e2): res["unequal"].append(i)
res["pass"] = res["pdnone_equal"] == res["pd_equal"] == res["pd_json_rows"] == len(ids)
print("T1REC_V2 " + json.dumps(res), flush=True)
