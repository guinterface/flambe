"""A2 frame sheets v1 (Lead 09:32 (2), step shS4; new file from research/01_docs/f88_1121/f88_render_frames_v1.py c3faa531, not changed): the same policy-camera render
(gate2_multi.policy_frame, unchanged) and the same sheet layout, for LISTED flights of one eval dir, centred on each flight's A2 arrival instead of score.py's t_success:
frames at the start state and every 10th state from 3 s before the A2 arrival time to 1 s after. A2 arrival = the first step of the first run of >= 10 consecutive steps with
horizontal distance to the door land point < 0.5 m, horizontal speed < 0.2 m/s, height <= 1.5 m above the land point, before contact, starting by budget - 3 s (a2() of
a2_pairs_v1.py / door_in_view_v1.py b2f7883d l109-118, unchanged; it returns the step here). A listed flight with no A2 arrival is reported and not drawn.
Writes <out>/<label>_<yard>_<id>_A2.png and <out>/a2sheets_<label>.json; prints F88_A2_DONE <label>: <n> sheets.
Usage: f88_render_a2_v1.py <eval dir> <label> <out dir> <id,id,...>"""
import json, os, sys, glob
import numpy as np
sys.path.insert(0, "/workspace/terra/flambe_eval")
import gate2_multi as g2
from score import clearance_fn


def a2_step(P, V, T, land, t_contact, budget):   # a2() of a2_pairs_v1.py l9-17, returning the arrival step (k - 9) instead of 1
    dh = np.linalg.norm(P[:, :2] - land[:2], axis=1); vh = np.linalg.norm(V[:, :2], axis=1); up = land[2] - P[:, 2]
    ok = (dh < 0.5) & (vh < 0.2) & (up <= 1.5)
    if t_contact is not None: ok &= T < t_contact
    run = 0
    for k in range(len(ok)):
        run = run + 1 if ok[k] else 0
        if run >= 10 and T[k - 9] <= budget - 3.0: return k - 9
    return None


def main(RD, LAB, OUT, IDS):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True); done = []; ej = glob.glob(f"{RD}/eval_*.json")[0]; E = json.load(open(ej)); y = E["yard"]; L = g2.land(y)
    FL = {f["id"]: f for f in E["flights"]}
    for i in IDS:
        f = FL[i]; z = np.load(f"{RD}/tracks_{y}/{i}.npz"); X = z["X"]; ka = a2_step(z["P"], z["V"], z["T"], L, f.get("t_contact"), f["budget_s"])
        if ka is None: print(f"[f88 a2] {y} {i}: no A2 arrival, not drawn", flush=True); continue
        T = np.arange(len(X)) / 20.0; K = [0] + [k for k in range(max(0, ka - 60), min(len(X) - 1, ka + 20) + 1, 10)]
        clr = clearance_fn(y)(X[K, :3]); d = np.linalg.norm(X[K, :3] - L, axis=1)
        fig, ax = plt.subplots(2, (len(K) + 1) // 2, figsize=(2.2 * ((len(K) + 1) // 2), 5.2))
        for a in ax.ravel(): a.axis("off")
        for a, k, dd, cc in zip(ax.ravel(), K, d, clr):
            a.imshow(np.asarray(g2.policy_frame(y, X[k])).transpose(1, 2, 0)); a.set_title(f"t {T[k]:.1f} s\nd {dd:.2f} m, clr {cc:.2f} m", fontsize=7)
        fig.suptitle(f"{LAB} {y} {i}: A2 arrival at t {ka / 20:.2f} s; score.py {f['outcome']}, closest {f['closest_m']:.2f} m, min clearance {f['min_clearance_m']:.2f} m, t_contact {f['t_contact']}", fontsize=8)
        fig.tight_layout(); png = f"{OUT}/{LAB}_{y}_{i}_A2.png"; fig.savefig(png, dpi=110); plt.close(fig)
        done.append({"png": png, "a2_step": int(ka), "record": f}); print(f"[f88 a2] {png}", flush=True)
    json.dump(done, open(f"{OUT}/a2sheets_{LAB}.json", "w"), indent=1); print(f"F88_A2_DONE {LAB}: {len(done)} sheets", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [s for s in sys.argv[4].split(",") if s])
