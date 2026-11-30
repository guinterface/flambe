"""CPU unit test of ds_search_v1.Search with a kinematic stand-in (yaw follows the command at <= 0.8 rad/s; position integrates v_des at 20 Hz) and scripted house boxes:
two houses at world bearings +60 deg (small box) and -100 deg (large box); the large one grows as the drone approaches. New file."""
import math, sys
import numpy as np
sys.path.insert(0, "/d"); import ds_search_v1 as ds
CAM = {"w": 640, "h": 360, "fx": 463.0, "fy": 463.0, "cx": 320.0, "cy": 180.0}
S = ds.Search(CAM); p = np.zeros(2); yaw = 0.0; log = []
H = {"small": (math.radians(60), 0.3, 20.0), "large": (math.radians(-100), 0.6, 60.0)}   # bearing, score, box side px at start
for k in range(20 * 120):
    house = None
    for name, (b, s, side) in H.items():
        rel = ds.wrap(b - yaw)
        if abs(rel) < math.radians(30):
            d = 25.0 - (np.dot(p, [math.cos(b), math.sin(b)]) if name == "large" else 0.0); sz = side * 25.0 / max(d, 1.0)
            U = CAM["cx"] + CAM["fx"] * math.tan(rel); u = U / CAM["w"] * 256 - 16
            cand = (s, u, 112.0, sz, sz)
            if house is None or sz * sz > house[3] * house[4]: house = cand
    v, yd, st = S.step(k, np.r_[p, 0.0], yaw, house)
    yaw = ds.wrap(yaw + float(np.clip(ds.wrap(yd - yaw) * 0.7, -0.8, 0.8)) / 20.0); p = p + v / 20.0
    if not log or log[-1][1] != st: log.append((k, st, round(math.degrees(yaw)), [round(x, 2) for x in p], getattr(S, "bear", None) and round(math.degrees(S.bear)), getattr(S, "end_why", None)))
for r in log: print(r)
first_move = [r for r in log if r[1] == "MOVE"][0]
print("TEST first scan length s", first_move[0] / 20, "| bearing picked deg", first_move[4], "(large house -100) | final state", log[-1][1], "| rounds", S.rounds)
