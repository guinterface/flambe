"""v4 (F278 (b), worker 11-30 07:4x; made by mk_oa_expert_v4.py from oa_expert_v3.py): adds observe(obj, x, k) = the see() + F245 sighting update of decide_oa for a state the
teacher did not fly (no control, no stats), and load(ex, obj, k0) = a fresh expert gets obj's seen map and its sightings shifted by -k0 (decide_oa counts k from its own t, so
the WIN test k - last stays the absolute step gap). Search state (target, route, blacklist, stuck counters) starts fresh in load(): a named limit. decide_oa unchanged. v3 docstring:
v3 (worker 11-29 16:5x, after the v2 debug: the drone explored but switched targets every 40 steps and dithered): a target is kept until reached (< 1.0 m), no longer a
frontier, or STUCK (distance to it not 0.5 m shorter over 100 steps: then blacklisted); search speed cap = goal_expert_v4 V_MAX (the expert's cruise cap) instead of 1.0 m/s.
Everything else = v2. v2 docstring:
v2 (worker 11-29 16:4x, after the syn_002 smoke: v1's nearest frontier sat under the drone (the forward camera never sees the cells beside / behind it), so the target was
reached at once and every searching flight hovered to the 120 s timeout; v1 also cost ~86 ms per step). Changes: frontier cells closer than MIN_D = 3.0 m to the drone are skipped; the
seen map is kept as the 2-D flight-band map only, updated from the ray samples that fall in the band; the fan is 32 x 18 rays marched at the grid cell (0.25 m); retarget when reached
(< 1.0 m), when the target is no longer a frontier, or every 40 steps. Everything else = v1. v1 docstring:
F271 observation-aware teacher, option (3)+A with DOOR_MEMORY=window|once (Direction C146; Reviewer 1 bar score/OBS_AWARE_TEACHER_BAR.md 47f9e8e0 as quoted by the Lead 13:4x).
New file; no existing file is edited. install(yard, ...) wraps goal_expert_v4.DirectGoalExpert.decide (terra/goalspec/v4/goal_expert_v4.py 1adf0d67 l155-194) IN THIS PROCESS ONLY.
 - Door seen at step k: F245 classify() == 0 for the door centre at the drone's pose (think_1128/f245_1128/door_seen_expert_v2.py fde2998f, unchanged).
 - Known: seen at any of the last WIN = 30 control steps (window: the student's HIST span, HIST_DT 10 x (HIST 4 - 1)) or ever (once).
 - Known -> the original decide() runs unchanged (goal_expert_v4 route + DoorYaw / ObsExpert, descent / stop unchanged; option A: full map).
 - Unknown -> FRONTIER search on the teacher's seen map (bar): seen voxels = a 64 x 36 ray fan of the F245 camera (carl.json fx fy cx cy, full attitude, body +x), marched at 0.125 m up to
   RANGE = 11.08 m on truth occ3d, first hit included, union over the flight so far (updated every step, also while known). Frontier cells (2-D, the flight band 1.0-2.5 m above
   ground): seen, free in the band, 4-neighbour of an unseen cell. Target: the nearest frontier cell (Euclidean); ties within +0.5 m go to the larger unseen area (unseen cells within
   2 m). Route: grid3d Grid.field (grid3d.py b41d18ac l182) to the target at the current height with ceil_h = CEIL_DEFAULT 3.0 and avoid_back False, the full map (option A);
   retargeted when reached (< 0.75 m), when the target is no longer a frontier, or every RETARGET = 20 steps. Control: the BASE controller goal_expert_v4.DirectGoalExpert._u
   (l196-206; not ObsExpert._u, whose cruise height comes from the door route) with v_des toward a carrot 1.0 m ahead (speed <= 1.0 m/s), z_set = the carrot height, yaw toward
   travel (current yaw when speed < 0.1). No door pose, bearing, goal field or door route enters any search-phase quantity (G2 checks it). No frontier left: hold position, yaw unchanged.
 - ALL_SEEN=1: known at every step, so decide() runs unchanged (G1).
API: install(yard, mem="window"|"once", all_seen=False, door_override=None); stats() -> counters; pop_known() -> per-frame teacher-known flags of the last flight. door_override = a door goal dict used for the teacher's door (G2) instead of goals.json's."""
import json, math
import numpy as np

WIN = 30; RANGE = 11.08; RETARGET = 10**9; STUCK = 100; BAND = (1.0, 2.5); MIN_D = 3.0; REACH = 1.0; NU, NV = 32, 18   # v2
_S = {}
_API = {}   # v4

def _cam_dirs(f245):
    u, v = np.meshgrid(np.linspace(0, 640, NU), np.linspace(0, 360, NV))
    d = np.stack([np.ones_like(u), (u - f245.CX) / f245.FX, (v - f245.CY) / f245.FY], -1).reshape(-1, 3); return d / np.linalg.norm(d, axis=1, keepdims=True)

def install(yard, mem="window", all_seen=False, door_override=None, yd="/workspace/synth_yards/yards"):
    import door_seen_expert_v2 as f245, goal_expert_v4 as gv, visual_expert_syn as ve, grid3d as g3
    from scipy.ndimage import uniform_filter
    t = np.load(f"{yd}/{yard}/recon/truth.npz"); occ = t["occ3d"].astype(bool); lo = t["lo"].astype(float); cell = float(t["cell"]); zg = -float(t["z_ground"])
    zc = lo[2] + (np.arange(occ.shape[2]) + 0.5) * cell; band = (zg - zc >= BAND[0]) & (zg - zc <= BAND[1]); free2 = ~occ[:, :, band].any(2)
    ctr, tris = f245.yard_geo(yard)
    if door_override is not None:
        sv = json.load(open(f"{yd}/{yard}/survey.json")); ctr = np.asarray(door_override["face_ned"], float) - np.array([0, 0, sv["door_height_m"] / 2])
    fg = f245.Grid(tris); dirs = _cam_dirs(f245); ss = np.arange(cell, RANGE, cell); kband = np.flatnonzero(band); ORIG = getattr(gv.DirectGoalExpert, "_oa_orig", gv.DirectGoalExpert.decide)
    gv.DirectGoalExpert._oa_orig = ORIG; _S.clear(); _S.update(steps=0, search=0, flights_seen=0, first_seen_k=[])

    def see(self, x):
        Rm = f245.qmat(x[None, 6:10])[0]; dw = dirs @ Rm.T; P = x[None, None, :3] + dw[:, None, :] * ss[None, :, None]; I = np.floor((P - lo) / cell).astype(int)
        inb = np.all((I >= 0) & (I < np.array(occ.shape)), axis=-1); Ic = np.where(inb[..., None], I, 0); hit = inb & occ[Ic[..., 0], Ic[..., 1], Ic[..., 2]]
        first = np.where(hit.any(1), hit.argmax(1), len(ss)); keep = (np.arange(len(ss))[None, :] <= first[:, None]) & inb & band[Ic[..., 2]]
        self._oa_seen[Ic[keep][:, 0], Ic[keep][:, 1]] = True   # v2: 2-D flight-band seen map

    def frontier_target(self, pos):
        s2 = self._oa_seen; fs = s2 & free2; un = ~s2
        nb = np.zeros_like(un); nb[1:] |= un[:-1]; nb[:-1] |= un[1:]; nb[:, 1:] |= un[:, :-1]; nb[:, :-1] |= un[:, 1:]
        F = fs & nb
        for b in self._oa_black: F[b] = False
        if not F.any(): return None
        ij = np.argwhere(F); C = np.c_[lo[0] + (ij[:, 0] + 0.5) * cell, lo[1] + (ij[:, 1] + 0.5) * cell]; d = np.linalg.norm(C - pos[None, :2], axis=1)
        far = d >= MIN_D; ij, C, d = ij[far], C[far], d[far]   # v2: not under the drone
        if not len(d): return None
        area = uniform_filter(un.astype(float), size=int(round(4.0 / cell)) | 1, mode="constant")[ij[:, 0], ij[:, 1]]
        near = np.flatnonzero(d <= d.min() + 0.5); j = near[np.argmax(area[near])]; return tuple(ij[j]), np.array([C[j, 0], C[j, 1], float(pos[2])])

    def search_step(self, k, pos, vel, q):
        if self._oa_tgt is not None:   # v3: stuck -> blacklist
            dcur = float(np.linalg.norm(self._oa_tgt[1][:2] - pos[:2]))
            if k - self._oa_tk >= STUCK and dcur > self._oa_d0 - 0.5: self._oa_black.add(self._oa_tgt[0]); self._oa_tgt = None
            elif k - self._oa_tk >= STUCK: self._oa_tk = k; self._oa_d0 = dcur
        if self._oa_tgt is None or np.linalg.norm(self._oa_tgt[1][:2] - pos[:2]) < REACH or not self._oa_isfront(self._oa_tgt[0]):
            self._oa_tgt = None; self._oa_route = None
            for _ in range(8):
                ft = frontier_target(self, pos)
                if ft is None: break
                f = self.gr.field(ft[1], g3.CEIL_DEFAULT, g3.R_FREE, gv.SOFT, avoid_back=False); R = f(np.asarray(pos, float)) if f is not None else None
                if R is not None and len(R) >= 2: self._oa_tgt = ft; self._oa_route = np.asarray(R, float); self._oa_tk = k; self._oa_d0 = float(np.linalg.norm(ft[1][:2] - pos[:2])); break
                self._oa_black.add(ft[0])
        if self._oa_route is None: v = np.zeros(2); z = float(pos[2]); yaw = ve.yaw_of(q)
        else:
            P = self._oa_route; L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            seg = np.argmin(np.linalg.norm(P - pos[None], axis=1)); s = min(L[-1], L[seg] + 1.0); c = np.array([np.interp(s, L, P[:, i]) for i in range(3)])
            dv = c[:2] - pos[:2]; dn = float(np.linalg.norm(dv)); sp = min(gv.V_MAX, 0.6 * (L[-1] - L[seg]) + 0.2); v = dv / (dn + 1e-9) * min(sp, dn * 2.0); z = float(c[2])
            yaw = math.atan2(v[1], v[0]) if float(np.linalg.norm(v)) > 0.1 else ve.yaw_of(q)
        u, _ = gv.DirectGoalExpert._u(self, pos, vel, q, v, z, yaw); return u

    def isfront(self, ij):
        i, j = ij; s2 = self._oa_seen
        if not (s2[i, j] and free2[i, j]): return False
        return bool((~s2[max(0, i - 1):i + 2, max(0, j - 1):j + 2]).any())

    def decide_oa(self, t, xcr, rgb=None, depth=None):
        if not hasattr(self, "_oa_seen"):
            self._oa_seen = np.zeros(occ.shape[:2], bool); self._oa_last = None; self._oa_tgt = None; self._oa_route = None; self._oa_tk = 0; self._oa_black = set(); self._oa_first = None
            self._oa_isfront = lambda ij: isfront(self, ij)
        x = np.asarray(xcr, float); k = int(round(t * ve.HZ_CTL))
        if all_seen: known = True
        else:
            see(self, x)
            if int(f245.classify(x[None], ctr, fg)[0]) == 0:
                self._oa_last = k
                if self._oa_first is None: self._oa_first = k; _S["first_seen_k"].append(k)
            known = self._oa_last is not None and (mem == "once" or k - self._oa_last <= WIN)
        _S["steps"] += 1; _S.setdefault("known_seq", []).append(1 if known else 0)   # per-frame teacher-known flag (Lead 13:5x: carried in the data for the concept mask)
        if known: return ORIG(self, t, xcr, rgb, depth)
        _S["search"] += 1; pos, vel, q = x[0:3], x[3:6], x[6:10]; u = search_step(self, k, pos, vel, q)
        self.vis = False; self.counts["search"] = self.counts.get("search", 0) + 1; self.step += 1; self.log.append(self.labels(xcr)); self._oa_label = tuple(self._guid); return u

    def oa_init(self):   # v4: the per-object init of decide_oa, same fields
        self._oa_seen = np.zeros(occ.shape[:2], bool); self._oa_last = None; self._oa_tgt = None; self._oa_route = None; self._oa_tk = 0; self._oa_black = set(); self._oa_first = None
        self._oa_isfront = lambda ij: isfront(self, ij)

    def observe(self, xcr, k):   # v4: decide_oa's observation lines only (see + sighting), no control, no _S
        if not hasattr(self, "_oa_seen"): oa_init(self)
        if all_seen: return
        x = np.asarray(xcr, float); see(self, x)
        if int(f245.classify(x[None], ctr, fg)[0]) == 0:
            self._oa_last = k
            if self._oa_first is None: self._oa_first = k

    _API.update(init=oa_init, observe=observe)   # v4
    gv.DirectGoalExpert.decide = decide_oa
    return decide_oa

def uninstall():
    import goal_expert_v4 as gv
    if hasattr(gv.DirectGoalExpert, "_oa_orig"): gv.DirectGoalExpert.decide = gv.DirectGoalExpert._oa_orig

def stats(): return dict(_S)

def pop_known():   # the teacher-known flags of the decide() calls since the last pop (one flight), 1 = door known
    q = _S.get("known_seq", []); _S["known_seq"] = []; return np.array(q, np.uint8)

class Shadow:   # v4: a bare object that carries a replayed observation state
    pass

def observe(obj, x, k): _API["observe"](obj, x, k)   # v4

def load(ex, obj, k0):   # v4: fresh search state; seen map copied; sightings shifted by -k0
    _API["init"](ex)
    if hasattr(obj, "_oa_seen"):
        ex._oa_seen = obj._oa_seen.copy(); ex._oa_last = None if obj._oa_last is None else obj._oa_last - k0; ex._oa_first = None if obj._oa_first is None else obj._oa_first - k0
