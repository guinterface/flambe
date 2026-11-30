"""OA-Wm subsample list (Direction C174 + Reviewer 1 Am6, Lead 07:49 / 08:14 (b)): the OA-W stream (W0 teacher flights of the g41v6 pass) cut to the current stream's frame count, seed 0.
New file; reads track lengths only (len(X) of each npz), never a result, outcome or G3 field. Run on the real W0 tracks only after G2 passes on every testable yard.
Rule (fixed before any real run):
  - Per yard, target = that yard's current stream frames: gate2 <yard dir>/tracks/<id>.npz len(X) over the gate2_multi.yard_data ids (train split, expert.json success, min_clearance_m
    >= 0.30). The sum over the 41 yards is the arm's frame count (5,402,225 expected, ARCH_LIST fix).
  - Eligible OA flights = W0 tracks of the SAME ids (the trainer reads the same copied expert.json, F278 (a)); an id without a W0 track is skipped and counted.
  - Order: numpy default_rng([SEED, yard number]) permutation of the eligible ids (SEED 0). Whole flights are taken in that order while they fit; MODE=exact (default): the next flight is
    cut to its first (target - taken) frames, so each yard hits its target exactly; MODE=whole: stop before the first flight that does not fit (yard total <= target).
  - A yard whose eligible OA frames are below target keeps all of them (counted as short).
Output <out json>: {"rule", "seed", "mode", "per_yard": {yard: {"target", "kept", "flights": [[id, frames_kept, frames_total]], "short"}}, "total_target", "total_kept",
  "grid_states" (sum over kept flights of ceil(frames_kept / 10): the HIST cache states a re-render needs), "missing_w0"}; prints OAWM_SUBSAMPLE_DONE with the totals and the md5 of the list.
usage: python3 oawm_subsample_v1.py <gate2 dir> <W0 root: <root>/<yard>/w0_tracks> <out json> [yard[:gate2dir] ...]   env SEED (0), MODE (exact|whole), YARDS_FILE (one yard[:dir] per line)"""
import hashlib, json, math, os, sys
import numpy as np

G, W0, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; SEED = int(os.environ.get("SEED", "0")); MODE = os.environ.get("MODE", "exact"); assert MODE in ("exact", "whole")
A = sys.argv[4:] or [l.strip() for l in open(os.environ["YARDS_FILE"]) if l.strip()]; Y = [(a.split(":") + [a])[:2] for a in A]


def nlen(p):
    with np.load(p) as z: return int(len(z["X"]))


def stream_ids(gd):   # gate2_multi.yard_data filter
    E = {r["id"]: r for r in json.load(open(f"{G}/{gd}/expert.json"))["flights"]}
    return [m["id"] for m in json.load(open(f"{G}/{gd}/starts.json"))["starts"] if m["split"] == "train" and E.get(m["id"], {}).get("outcome") == "success"
            and E[m["id"]].get("min_clearance_m", 0) >= 0.30]


rep = {"rule": "per-yard target = current stream frames; same ids; rng([seed, yard number]) order; whole flights, last cut (exact)", "seed": SEED, "mode": MODE, "per_yard": {}, "missing_w0": 0}
for y, gd in Y:
    ids = stream_ids(gd); tgt = sum(nlen(f"{G}/{gd}/tracks/{i}.npz") for i in ids)
    el = [i for i in ids if os.path.exists(f"{W0}/{y}/w0_tracks/{i}.npz")]; rep["missing_w0"] += len(ids) - len(el)
    rng = np.random.default_rng([SEED, int(y.split("_")[1])]); order = [el[j] for j in rng.permutation(len(el))]
    kept, fl = 0, []
    for i in order:
        n = nlen(f"{W0}/{y}/w0_tracks/{i}.npz")
        if kept + n <= tgt: fl.append([i, n, n]); kept += n
        else:
            if MODE == "exact" and tgt - kept > 0: fl.append([i, tgt - kept, n]); kept = tgt
            break
        if kept == tgt: break
    rep["per_yard"][y] = {"target": tgt, "kept": kept, "flights": fl, "short": kept < tgt}
rep["total_target"] = sum(v["target"] for v in rep["per_yard"].values()); rep["total_kept"] = sum(v["kept"] for v in rep["per_yard"].values())
rep["grid_states"] = sum(math.ceil(k / 10) for v in rep["per_yard"].values() for _, k, _ in v["flights"])
s = json.dumps(rep, indent=1); open(OUT, "w").write(s)
print("OAWM_SUBSAMPLE_DONE " + json.dumps({k: rep[k] for k in ("seed", "mode", "total_target", "total_kept", "grid_states", "missing_w0")} | {"yards": len(Y), "short_yards": sum(v["short"] for v in rep["per_yard"].values()),
      "flights": sum(len(v["flights"]) for v in rep["per_yard"].values()), "list_md5": hashlib.md5(s.encode()).hexdigest()}), flush=True)
