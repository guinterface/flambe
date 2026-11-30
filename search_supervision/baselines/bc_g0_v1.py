"""BC G0 (BODY-commit, Reviewer 1 bar Amendment 1 to BASELINE_DETSEARCH_BAR.md 79550722, bar l7; BC_DESIGN.md): BODY s0's door-visible concept on stored frames of 4 training yards.
New file, CPU only, reads only training-yard data. Frames = the f100_hist_dt10_v1 stream grid states (frozen DINOv2-small [CLS, patch-mean] of the stored renders' 224 crop) of every
stream flight of syn_002, syn_013, syn_025, syn_040. Detector = sigmoid(ch(sh(F))[:, 4]) with BODY s0's own sh + inner.ch weights (lineh/body_s0 ckpt, md5 checked), exactly the
H13Student.head_in concept path (lead_g2_dagger_78v13n.py l376-380). Truth = F245 class (door_seen_expert_v2.classify) at the gate2 track state X[K].
Rule fixed before the run (training yards only):
  - fire rate = share of class-0 frames with p >= TAU; false fires = share of class != 0 frames with p >= TAU; TAU grid 0.05 .. 0.95 step 0.05.
  - TAU chosen = the grid value with the largest (fire rate - false fire rate) among those with false fires <= 0.20; G0 PASS iff its fire rate >= 0.50 (bar l7).
  - M consecutive firings are evaluated at grid spacing (M grid states = 10 M control steps), M = 1, 2, 3: reported, not gated (a limit: the cache holds every 10th state only).
  - per flight: first fire vs first class-0 grid state (delay in grid states), and flights with a fire before any class-0 state (would commit to a wrong place).
usage (figs-sv; mounts /g2 gate2 ro, /h f100 cache ro, /fz F245 dir ro, synth_yards as the gates): python3 bc_g0_v1.py <ckpt> <ckpt md5> <out json>"""
import hashlib, json, os, sys
import numpy as np, torch

CK, CKM, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; YS = ["syn_002", "syn_013", "syn_025", "syn_040"]; TAUS = np.round(np.arange(0.05, 0.96, 0.05), 2)
assert hashlib.md5(open(CK, "rb").read()).hexdigest() == CKM, "ckpt md5"
sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/fz"); import door_seen_expert_v2 as f245
c = torch.load(CK, map_location="cpu", weights_only=False); st = c["state"]
assert c["h13"]["joint"] and c["h13"]["feat"] == "cls_mean" and c["concept_in"]["ncl"] == 17
sh = torch.nn.Sequential(torch.nn.Linear(768, 512), torch.nn.LayerNorm(512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.LayerNorm(512), torch.nn.GELU())
ch = torch.nn.Sequential(torch.nn.Linear(512, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 17))
sh.load_state_dict({k[3:]: v for k, v in st.items() if k.startswith("sh.")}); ch.load_state_dict({k[9:]: v for k, v in st.items() if k.startswith("inner.ch.")}); sh.eval(); ch.eval()
rows = {}; per_flight = []
for y in YS:
    ctr, tris = f245.yard_geo(y); gr = f245.Grid(tris); P, C = [], []
    for f in sorted(os.listdir(f"/h/stream/{y}")):
        z = np.load(f"/h/stream/{y}/{f}"); K = z["K"]; X = np.load(f"/g2/{y}/tracks/{f}")["X"].astype(float)
        assert int(z["n"]) == len(X), (y, f, int(z["n"]), len(X))
        with torch.no_grad(): p = torch.sigmoid(ch(sh(torch.tensor(z["F"].astype(np.float32))))[:, 4]).numpy()
        cl = np.asarray(f245.classify(X[K], ctr, gr)).astype(int); P.append(p); C.append(cl)
        per_flight.append({"yard": y, "id": f[:-4], "p": p, "c0": cl == 0})
    rows[y] = (np.concatenate(P), np.concatenate(C))
p = np.concatenate([r[0] for r in rows.values()]); cl = np.concatenate([r[1] for r in rows.values()]); pos = cl == 0
grid = [{"tau": float(t), "fire_rate_class0": round(float((p[pos] >= t).mean()), 4), "false_fire_rate": round(float((p[~pos] >= t).mean()), 4)} for t in TAUS]
ok = [g for g in grid if g["false_fire_rate"] <= 0.20]; best = max(ok, key=lambda g: g["fire_rate_class0"] - g["false_fire_rate"]) if ok else None
def mrun(q, M):   # fires at grid state i if q[i-M+1..i] all >= TAU
    r = np.zeros(len(q), bool)
    for i in range(M - 1, len(q)): r[i] = q[i - M + 1:i + 1].all()
    return r
mstep = {}; fl = {}
if best:
    T = best["tau"]
    for M in (1, 2, 3):
        fp = [mrun(d["p"] >= T, M) for d in per_flight]; a = np.concatenate(fp); c0 = np.concatenate([d["c0"] for d in per_flight])
        mstep[M] = {"fire_rate_class0": round(float(a[c0].mean()), 4), "false_fire_rate": round(float(a[~c0].mean()), 4)}
    dl, early, never_fire, never_c0 = [], 0, 0, 0
    for d in per_flight:
        q = d["p"] >= T; i0 = int(np.argmax(d["c0"])) if d["c0"].any() else None; iq = int(np.argmax(q)) if q.any() else None
        if i0 is None: never_c0 += 1
        if iq is None: never_fire += 1
        if iq is not None and (i0 is None or iq < i0): early += 1
        if iq is not None and i0 is not None and iq >= i0: dl.append(iq - i0)
    fl = {"flights": len(per_flight), "fire_before_any_class0": early, "never_fire": never_fire, "never_class0": never_c0,
          "first_fire_delay_grid_states_median": float(np.median(dl)) if dl else None, "first_fire_delay_grid_states_p90": float(np.percentile(dl, 90)) if dl else None}
peryard = {y: {"frames": int(len(r[0])), "class0": int((r[1] == 0).sum()), **({"fire_rate_class0": round(float((r[0][r[1] == 0] >= best["tau"]).mean()), 4) if (r[1] == 0).any() else None,
           "false_fire_rate": round(float((r[0][r[1] != 0] >= best["tau"]).mean()), 4)} if best else {})} for y, r in rows.items()}
rep = {"ckpt": CK, "ckpt_md5": CKM, "yards": YS, "frames": int(len(p)), "class0_frames": int(pos.sum()), "grid": grid, "chosen": best, "G0_pass": bool(best and best["fire_rate_class0"] >= 0.50),
       "m_consecutive_grid": mstep, "per_flight": fl, "per_yard": peryard, "limit": "frames = 10-step grid states of the stream flights; M evaluated at grid spacing"}
json.dump(rep, open(OUT, "w"), indent=1); print("BC_G0_DONE " + json.dumps({k: rep[k] for k in ("frames", "class0_frames", "chosen", "G0_pass")}), flush=True)
