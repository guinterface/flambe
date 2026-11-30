"""v2 (Reviewer 1 14:3x, quoted: 'Teacher-known = F245 class 0 at any step in the window [k-29, k] of the same track: stream from the stored F245 classes, DAgger/recovery from
F245 classify on each row's own student track.' + the dose by F245 class): window [k-29, k] (v1 used [k-30, k], 31 steps: stopped, not used); stream classes read from F245's stored
door_seen_v1_out/cls_stream_<yard>.npz (length checked against the pool); DAgger / recovery pools classified with F245 classify() (a recovery pool = the student track, then the
recovery rows, as the trainer builds it); summary adds flag-0 share by F245 class per kind. v1 docstring:
F273 / S4sM flag data (Direction C147; the flag Reviewer 1 confirms in S4sM's bar): per pool state, 1 if the door was visible to the student by F245 class 0 at any of the last
WIN = 30 control steps of that pool (the student's HIST span, HIST_DT 10 x (HIST 4 - 1)), else 0. CPU, read-only except <out dir>.
Pools: built by the trainer's own functions (lead_g2_dagger_78v13o_s4scm_v1.py imported as a module: h13_stream_pools for the 41 stream yards in F245's STREAM order, YARD_DIRS
syn_034-037 -> *_v4; h13_dag_pools for the 4 Line H DAgger / recovery files), so names and lengths are the trainer's. Classes: F245 classify() (think_1128/f245_1128/door_seen_expert_v2.py
fde2998f, unchanged) on every pool state. Files: <out>/<cache name> with 'flag' (uint8), named and sized as the HIST cache's (stream/<yard>/<id>.npz: the track; trk/<track path>.npz:
the student track; rec/<rec path>/<flight>.npz: the FULL recovery pool, track + rows, as the cache's n). Every name and length is checked against the grey cache f259_fake_dt10_v1 (same
names; n per file). Window over a recovery pool runs over track then rows. Writes cm_manifest.md5 (8-char md5 + name) and flags_summary.json.
usage: python3 build_s4sm_flags_v1.py <out dir> [workers]   (figs-sv; /g2, /yd synth_yards/yards, /nyd, /scratch yards, /f F245 dir, /t this dir, /fc grey cache ro)"""
import hashlib, json, os, sys
import numpy as np
from multiprocessing import Pool
OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8; WIN = 30; G = "/g2"
os.environ.setdefault("YARD_DIRS", "syn_034:syn_034_v4,syn_035:syn_035_v4,syn_036:syn_036_v4,syn_037:syn_037_v4")
sys.argv = ["door_seen_expert_v2.py", OUT, str(NW)]; sys.path.insert(0, "/f"); import door_seen_expert_v2 as f245
sys.path.insert(0, "/t"); import lead_g2_dagger_78v13o_s4scm_v1 as tr
DAG = "/g2/r78/round1/s0/fly/dag_s0.npz,/g2/r78/round1/s0/fly/rec_s0.npz,/g2/f82/n16_v1/s0/fly/dag_s0.npz,/g2/f82/n16_v1/s0/fly/rec_s0.npz"

def window(c): z = (c == 0).astype(np.int32); cs = np.r_[0, np.cumsum(z)]; k = np.arange(len(c)); return ((cs[k + 1] - cs[np.maximum(0, k - (WIN - 1))]) > 0).astype(np.uint8)   # [k-29, k]

def jobs():
    J = {}
    for y in f245.STREAM:
        ids, P, _, _ = tr.h13_stream_pools(G, y)
        for i, p in zip(ids, P): J.setdefault(y, []).append((f"stream/{y}/{i}.npz", p))
    tr.h13_dag_pools(DAG, G)
    for key, N in tr._HPN.items():
        P = tr._HP[key]; y = None
        nm_t = N["trk"]; y = nm_t.split("/")[-2]
        if N["rec"]: J.setdefault(y, []).append((N["rec"][0], P)); J.setdefault(y, []).append((nm_t, P[:N["rec"][1]]))
        else: J.setdefault(y, []).append((nm_t, P))
    return J

def work(a):
    y, items = a; ctr, tris = f245.yard_geo(y); gr = f245.Grid(tris); out = []
    SC = np.load(f"/f/door_seen_v1_out/cls_stream_{y}.npz") if os.path.exists(f"/f/door_seen_v1_out/cls_stream_{y}.npz") else None
    for nm, P in items:
        if nm.startswith("stream/"): c = SC[nm.split("/")[-1][:-4]].astype(np.int8); assert len(c) == len(P), f"{nm}: stored classes {len(c)} != pool {len(P)}"
        else: c = f245.classify(np.asarray(P, float), ctr, gr)
        fl = window(c); p = f"{OUT}/{nm}"; os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p[:-4] + ".tmp.npz", flag=fl); os.replace(p[:-4] + ".tmp.npz", p)
        out.append((nm, int(len(fl)), int(fl.sum()), [int(((c == q) & (fl == 0)).sum()) for q in range(5)], [int((c == q).sum()) for q in range(5)]))
    return y, out

if __name__ == "__main__":
    J = jobs(); items = [(y, list({nm: P for nm, P in v}.items())) for y, v in J.items()]   # a student track shared by a DAgger and a recovery pool is written once (same states)
    print(f"yards {len(items)}, files {sum(len(v) for _, v in items)}", flush=True); R = []
    with Pool(NW) as p:
        for y, out in p.imap_unordered(work, items): R += out; print("done", y, len(out), flush=True)
    bad = []
    for nm, n, *_ in R:
        fc = f"/fc/{nm}"
        if not os.path.exists(fc): bad.append((nm, "not in grey cache")); continue
        if int(np.load(fc)["n"]) != n: bad.append((nm, f"n {int(np.load(fc)['n'])} != {n}"))
    ncache = sum(len(fs) for _, _, fs in os.walk("/fc") if True) - sum(1 for _, _, fs in os.walk("/fc") for f in fs if not f.endswith(".npz"))
    L = sorted(r[0] for r in R)
    with open(f"{OUT}/cm_manifest.md5", "w") as f:
        for nm in L: f.write(f"{hashlib.md5(open(f'{OUT}/{nm}', 'rb').read()).hexdigest()[:8]} {nm}\n")
    S = {"files": len(R), "grey_cache_npz_files": ncache, "name_or_length_mismatch": bad[:10], "n_mismatch": len(bad), "states": sum(r[1] for r in R), "flag1_states": sum(r[2] for r in R),
         "by_kind": {k: {"files": sum(1 for r in R if r[0].startswith(k)), "states": sum(r[1] for r in R if r[0].startswith(k)), "flag1": sum(r[2] for r in R if r[0].startswith(k)),
                     "flag0_share": round(1 - sum(r[2] for r in R if r[0].startswith(k)) / max(sum(r[1] for r in R if r[0].startswith(k)), 1), 4),
                     "dose_by_f245_class (flag0 / states of that class)": {q: [sum(r[3][i] for r in R if r[0].startswith(k)), sum(r[4][i] for r in R if r[0].startswith(k))] for i, q in enumerate(("0 in view", "1 behind", "2 side", "3 top/bottom", "4 occluded"))}} for k in ("stream/", "trk/", "rec/")},
         "manifest_md5": hashlib.md5(open(f"{OUT}/cm_manifest.md5", "rb").read()).hexdigest(), "window_steps": WIN}
    json.dump(S, open(f"{OUT}/flags_summary.json", "w"), indent=1); print("S4SM_FLAGS_DONE " + json.dumps(S), flush=True)
