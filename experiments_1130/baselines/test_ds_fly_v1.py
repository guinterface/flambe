"""CPU test of ds_fly_v1 (no card): frame_fn stub returns a grey frame and remembers the state; det_fn stub = a TRUTH detector: door score 0.9 when F245 class 0 (else 0), box centre =
the projected door centre (points_ned mean) in crop px, box height set so ds_detect_v1.range_r2 returns the true distance; house score 0 (search moves along its heading).
So the test checks the harness (estimate, hand-over, moved-goal expert, fallback, scoring), not the detector. usage: python3 test_ds_fly_v1.py <yard> <arm> <N starts> <out dir>"""
import json, os, sys
import numpy as np
Y, ARM, NS, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.argv = ["x", "/tmp", "1"]; sys.path.insert(0, "/d"); sys.path.insert(0, "/fz")
import ds_fly_v1 as df
df.winit(Y)
import door_seen_expert_v2 as f245
from scipy.spatial.transform import Rotation
G = "/g2"; GJ = json.load(open(f"/workspace/synth_yards/yards/{Y}/goals.json")); D0 = [g for g in GJ["goals"] if g["id"] == "door"][0]; C = np.mean(np.asarray(D0["points_ned"], float), 0)
ctr, tris = f245.yard_geo(Y); fgr = f245.Grid(tris); ST = {}
def frame_fn(yard, x): ST["x"] = np.asarray(x, float).copy(); return np.full((3, 224, 224), 128, np.uint8)
def det_fn(ims):
    x = ST["x"]; cl = int(f245.classify(x[None], ctr, fgr)[0]); b = Rotation.from_quat(x[6:10]).as_matrix().T @ (C - x[:3]); dist = float(np.linalg.norm(C - x[:3]))
    if cl != 0 or b[0] <= 0.1: return [{"door": (0.0, 112.0, 112.0, 10.0, 10.0), "house": (0.0, 112.0, 112.0, 10.0, 10.0)}]
    U = df.CX + df.FX * b[1] / b[0]; V = df.CY + df.FY * b[2] / b[0]; h = df.FY * 2.0 / dist * 256.0 / 360.0
    return [{"door": (0.9, U / df.W * 256 - 16, V / df.H * 256 - 16, h * 0.5, h), "house": (0.0, 112.0, 112.0, 10.0, 10.0)}]
E = {r["id"]: r for r in json.load(open(f"{G}/{Y}/expert.json"))["flights"]}
S = [dict(s, t_expert_s=E[s["id"]]["t_landed_s"]) for s in json.load(open(f"{G}/{Y}/starts.json"))["starts"] if s["split"] == "test" and E.get(s["id"], {}).get("outcome") == "success"][:NS]
os.environ["EVAL_OUT"] = OUT; os.environ["KEEP_TRACKS"] = "1"
for s in S:
    r = df.fly_one((G, Y, s, ARM, det_fn, frame_fn))
    print("DSFLYTEST", json.dumps({k: r.get(k) for k in ("id", "arm", "outcome", "success", "n_det", "handover_k", "first_class0_k", "fallbacks", "replans", "false_fires", "closest_m", "flown_s", "t_contact")}, default=float), flush=True)
