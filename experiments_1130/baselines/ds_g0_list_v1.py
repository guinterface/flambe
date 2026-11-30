"""DS G0 frame list (bar l7; DS_PORT_PLAN.md section 5): stored stream grid states of 4 training yards (syn_002, syn_013, syn_025, syn_040; the f100_hist_dt10_v1 grid, every 10th
state of every stream flight), labelled by F245 class at the gate2 track state; seed 0 draws N0 class-0 and N1 class != 0 states, spread over the 4 yards in proportion to each yard's
count. New file, CPU only, training yards only. Output <out json>: {"rule", "seed", "frames": [{"yard", "id", "k", "cls", "x": [10]}], "per_yard"}; prints DS_G0_LIST_DONE + md5.
usage (figs-sv; /g2 gate2 ro, /h f100 cache ro, /fz F245 dir ro, synth_yards): python3 ds_g0_list_v1.py <out json> [N0 1000] [N1 1000]"""
import hashlib, json, os, sys
import numpy as np
OUT = sys.argv[1]; N0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; N1 = int(sys.argv[3]) if len(sys.argv) > 3 else 1000; YS = ["syn_002", "syn_013", "syn_025", "syn_040"]
sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/fz"); import door_seen_expert_v2 as f245
A = []
for y in YS:
    ctr, tris = f245.yard_geo(y); gr = f245.Grid(tris)
    for f in sorted(os.listdir(f"/h/stream/{y}")):
        K = np.load(f"/h/stream/{y}/{f}")["K"]; X = np.load(f"/g2/{y}/tracks/{f}")["X"].astype(float); cl = np.asarray(f245.classify(X[K], ctr, gr)).astype(int)
        A += [(y, f[:-4], int(k), int(c), X[k]) for k, c in zip(K, cl)]
rng = np.random.default_rng(0); pos = [a for a in A if a[3] == 0]; neg = [a for a in A if a[3] != 0]
pick = [pos[i] for i in sorted(rng.choice(len(pos), N0, replace=False))] + [neg[i] for i in sorted(rng.choice(len(neg), N1, replace=False))]
rep = {"rule": "uniform over all grid states of the 4 yards, N0 class 0 + N1 class != 0, seed 0", "seed": 0, "pool": {"class0": len(pos), "other": len(neg)},
       "frames": [{"yard": y, "id": i, "k": k, "cls": c, "x": [round(float(v), 9) for v in x]} for y, i, k, c, x in pick],
       "per_yard": {y: {"class0": sum(1 for p in pick if p[0] == y and p[3] == 0), "other": sum(1 for p in pick if p[0] == y and p[3] != 0)} for y in YS}}
s = json.dumps(rep); open(OUT, "w").write(s)
print("DS_G0_LIST_DONE " + json.dumps({"frames": len(pick), "pool": rep["pool"], "per_yard": rep["per_yard"], "md5": hashlib.md5(s.encode()).hexdigest()}), flush=True)
