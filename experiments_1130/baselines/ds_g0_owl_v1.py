"""DS G0 detector run (bar l7; DS_PORT_PLAN.md section 5). GPU, figs-sv. New file. For each frame of the G0 list (ds_g0_list_v1.py output; 4 training yards, F245 class known),
renders the policy-camera 224 crop with gate2_multi.policy_frame (the students' own view, unchanged) and runs terra/s10/perception.py owl_detect (OWLv2 base-patch16-ensemble,
prompt 'a front door', unchanged) with perception.DET_THR set to 0.0 in this process only, so the best box's score is kept for every frame (the threshold grid is applied offline).
Writes <out>/ds_g0_raw.json ([{yard, id, k, cls, score, u, v}] in list order) and 40 sample PNGs (the first 20 class-0 and 20 other frames of the list, score in the title).
usage: python3 ds_g0_owl_v1.py <list json> <out dir> [batch 16]"""
import json, os, sys
import numpy as np
LIST, OUT = sys.argv[1], sys.argv[2]; BS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
sys.path.insert(0, "/workspace/terra/flambe_eval"); sys.path.insert(0, "/workspace/terra/s10")
import gate2_multi as g2, perception as pc
pc.DET_THR = 0.0
F = json.load(open(LIST))["frames"]; os.makedirs(OUT, exist_ok=True); res = []; buf = []
def flush():
    imgs = [np.asarray(g2.policy_frame(f["yard"], np.asarray(f["x"], float))).transpose(1, 2, 0).astype(np.uint8) for f in buf]
    for f, im, r in zip(buf, imgs, pc.owl_detect(imgs)):
        res.append({"yard": f["yard"], "id": f["id"], "k": f["k"], "cls": f["cls"], "score": round(float(r[0]), 5), "u": round(float(r[1]), 2), "v": round(float(r[2]), 2)})
        n0 = sum(1 for q in res if q["cls"] == 0); n1 = len(res) - n0
        if (f["cls"] == 0 and n0 <= 20) or (f["cls"] != 0 and n1 <= 20):
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(2.4, 2.6)); ax.imshow(im); ax.plot(r[1], r[2], "r+", ms=10); ax.axis("off")
            ax.set_title(f"{f['yard']} {f['id']} k{f['k']}\nF245 class {f['cls']}, score {r[0]:.3f}", fontsize=6); fig.tight_layout()
            fig.savefig(f"{OUT}/{'c0' if f['cls'] == 0 else 'cx'}_{f['yard']}_{f['id']}_k{f['k']}.png", dpi=120); plt.close(fig)
    buf.clear()
for i, f in enumerate(F):
    buf.append(f)
    if len(buf) == BS: flush()
    if (i + 1) % 200 == 0: print(f"[ds g0] {i + 1}/{len(F)}", flush=True)
if buf: flush()
json.dump(res, open(f"{OUT}/ds_g0_raw.json", "w")); print(f"DS_G0_RENDER_DONE {len(res)}", flush=True)
