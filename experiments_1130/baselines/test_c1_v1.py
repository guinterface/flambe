"""CPU test of gate2_multi_kt_gc_c1.py (C1_LATCH.md). Stub policy (no checkpoint, no render, no card): the model returns a scripted normalised chunk (sy 1, my 0); policy_frame
returns a grey frame; torch device 'cuda' is mapped to CPU inside this process only. One configuration per process (fresh integrator state). usage:
  python3 test_c1_v1.py <module: kt_gc|c1> <script: hover|flag40> <yard> <out npz>     (C1_LATCH from env)
Scripts: hover = chunk rows (0, 0, 0, 0, 0) every step (flag never on); flag40 = rows (0, 0, 0, 0, 0) until step 40, then (0, 0, 0, 0, 1) (flag on, speed 0)."""
import json, os, sys
import numpy as np, torch
MOD, SCR, Y, OUT = sys.argv[1:5]
_t = torch.tensor; torch.tensor = lambda *a, device=None, **k: _t(*a, **k)   # test only: cuda -> cpu
_to = torch.nn.Module.to; torch.nn.Module.to = lambda self, *a, **k: self
sys.argv = ["x"]; import importlib
M = importlib.import_module("gate2_multi_kt_gc" if MOD == "kt_gc" else "gate2_multi_kt_gc_c1")
import gate1_student as g1
K = g1.K; STEP = {"k": 0}
class Stub(torch.nn.Module):
    def forward(self, x):
        k = STEP["k"]; STEP["k"] += 1; row = np.zeros(5, np.float32)
        if SCR == "flag40" and k >= 40: row[4] = 1.0
        return _t(np.tile(row, K)[None])
    def load_state_dict(self, *a, **k): pass
    def eval(self): return self
g1.build = lambda seed: Stub(); M.policy_frame = lambda yard, x: np.full((1, 224, 224, 3), 128, np.uint8) if False else np.full((3, 224, 224), 128, np.uint8)
g1.prep = lambda a: np.zeros((1, 3, 224, 224), np.float32)
torch.load = lambda *a, **k: {"state": {}, "sy": np.ones(K * 5, np.float32), "my": np.zeros(K * 5, np.float32)}
os.environ["EVAL_OUT"] = os.path.dirname(OUT); os.environ["KEEP_TRACKS"] = "1"; os.environ["LOG_CMD"] = "1"
M.winit()
E = {r["id"]: r for r in json.load(open(f"/g2/{Y}/expert.json"))["flights"]}
s = [dict(s, t_expert_s=E[s["id"]]["t_landed_s"]) for s in json.load(open(f"/g2/{Y}/starts.json"))["starts"] if s["split"] == "test" and E.get(s["id"], {}).get("outcome") == "success"][0]
r = M.fly_one(("/g2", Y, "stub", s))
z = dict(np.load(f"{os.path.dirname(OUT)}/tracks_{Y}/{s['id']}.npz"))
np.savez(OUT, R=json.dumps(r, default=float), **z); print("C1TEST", MOD, SCR, os.environ.get("C1_LATCH", "-"), json.dumps({k: r[k] for k in r if k in ("outcome", "c1", "id")}, default=float), "steps", len(z["X"]), flush=True)
