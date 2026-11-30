"""DS scripted search v1 (DS_PORT_PLAN_v2.md section 1; design BASELINE_DETSEARCH_1128.md 2ffe5a81 l7: 'Yaw scan in place (one full turn at the policy's yaw-rate limit), then move toward
the largest house in view and scan again. Uses only the camera and onboard state'). New file, no simulator imports: a pure state machine the flight loop calls once per control step.
Inputs per step: k, the arm's position estimate p_hat (odometry or true, used only for distance moved), true yaw (attitude from the IMU), and, on detection steps, the best 'a house'
box (score, u, v, w, h in 224-crop px) or None. Output: (v_des_xy world, yaw_des, state). Height is held by the caller (z_set = start height).
States:
  SCAN  yaw_des = yaw + 1.0 rad (the controller saturates at its 0.8 rad/s yaw-rate limit, goal_expert_v4 _u l205) until the accumulated turn >= 2 pi; v_des 0 (velocity damping);
        the largest house box with score >= HOUSE_THR seen during the turn is kept, with its world bearing = yaw at that frame + the box centre's azimuth.
  MOVE  v_des = V_MOVE toward the kept bearing, yaw_des = that bearing; ends when a house box at score >= HOUSE_THR has height >= H_STOP (fraction of 224), or distance moved
        >= D_MOVE, or MOVE_MAX_S elapsed. No house kept in the scan: MOVE along the current heading (named).
  then SCAN again; after N_ROUNDS scans: HOLD (v_des 0, yaw held).
Parameters (fixed on training yards, md5-listed in ds_config_v1.json before any new-yard flight): HOUSE_THR, H_STOP, D_MOVE, V_MOVE, MOVE_MAX_S, N_ROUNDS."""
import math
import numpy as np

DEF = dict(HOUSE_THR=0.10, H_STOP=0.60, D_MOVE=8.0, V_MOVE=1.0, MOVE_MAX_S=15.0, N_ROUNDS=4, HZ=20.0)


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


class Search:
    def __init__(self, cam, **kw):
        self.c = dict(DEF, **kw); self.cam = cam; self.state = "SCAN"; self.rounds = 0; self._new_scan(None)

    def _new_scan(self, yaw):
        self.turned = 0.0; self.yaw_prev = yaw; self.best = None   # (area, bearing)

    def azimuth(self, u):   # crop px u -> azimuth in the body frame (y right = +), as s10 crop_px_to_ray_body
        U = (u + 16.0) / 256.0 * self.cam["w"]; return math.atan2((U - self.cam["cx"]) / self.cam["fx"], 1.0)

    def step(self, k, p_hat, yaw, house=None):
        c = self.c
        if self.state == "SCAN":
            if self.yaw_prev is not None: self.turned += abs(wrap(yaw - self.yaw_prev))
            self.yaw_prev = yaw
            if house is not None and house[0] >= c["HOUSE_THR"]:
                area = house[3] * house[4]
                if self.best is None or area > self.best[0]: self.best = (area, wrap(yaw + self.azimuth(house[1])))
            if self.turned >= 2 * math.pi:
                self.rounds += 1
                if self.rounds >= c["N_ROUNDS"]: self.state = "HOLD"; self.hold_yaw = yaw
                else:
                    self.state = "MOVE"; self.bear = self.best[1] if self.best is not None else yaw; self.no_house = self.best is None
                    self.p0 = np.asarray(p_hat, float)[:2].copy(); self.k0 = k
                return self.step(k, p_hat, yaw, None) if self.state != "SCAN" else (np.zeros(2), wrap(yaw + 1.0), "SCAN")
            return np.zeros(2), wrap(yaw + 1.0), "SCAN"
        if self.state == "MOVE":
            moved = float(np.linalg.norm(np.asarray(p_hat, float)[:2] - self.p0)); el = (k - self.k0) / c["HZ"]
            near = house is not None and house[0] >= c["HOUSE_THR"] and house[4] / 224.0 >= c["H_STOP"]
            if near or moved >= c["D_MOVE"] or el >= c["MOVE_MAX_S"]:
                self.state = "SCAN"; self._new_scan(yaw); self.end_why = "near" if near else ("dist" if moved >= c["D_MOVE"] else "time")
                return np.zeros(2), wrap(yaw + 1.0), "SCAN"
            return c["V_MOVE"] * np.array([math.cos(self.bear), math.sin(self.bear)]), self.bear, "MOVE"
        return np.zeros(2), self.hold_yaw, "HOLD"
