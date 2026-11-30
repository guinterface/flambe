"""Plannability pre-check of the F271 G2 moved door (worker 11-30 07:4x, challenger 07:35): per yard, oa_gates_v6 cand() for 180 / 90 / 270 deg (copied as oa_regen_v1.cand_moved)
and the same build test the gates run (ge.fly_one(TR[0], _build_only) with the moved goals through JShim, ge.MAX_S 300). One spawned process per yard (YARD is read at import).
Says only which yards will be G2-testable; reads no flight, no G2 or G3 result. usage: python3 oa_wallcheck_v1.py <out json> yard[:gate2dir] ..."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

def one(arg):
    y, gd = arg; sys.path.insert(0, "/n"); import oa_regen_v1 as r; r.winit(y, mem=None, cap=300.0); import lead_expert_yard as ge
    TR = [m for m in json.load(open(f"/g2/{gd}/starts.json"))["starts"] if m["split"] == "train"]; tried = []
    for deg in (180, 90, 270):
        cd = r.cand_moved(y, deg)
        if cd is None: tried.append({"deg": deg, "plannable": False, "why": "normal not axis-aligned"}); continue
        r.shim(y, cd[0])
        try: rb = ge.fly_one(dict(TR[0], _build_only=True)); ok = not isinstance(rb, dict) and rb[0].pose is not None; why = "ok" if ok else (rb.get("error", "no pose") if isinstance(rb, dict) else "no pose")
        except Exception as e: ok = False; why = f"{type(e).__name__}: {e}"[:120]
        r.shim(y, None); tried.append({"deg": deg, "plannable": bool(ok), "why": why})
        if ok: break
    return {"yard": y, "tried": tried, "testable": any(t["plannable"] for t in tried)}

if __name__ == "__main__":
    out = sys.argv[1]; Y = [(a.split(":") + [a])[:2] for a in sys.argv[2:]]; R = []
    for y, gd in Y:
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as p: R.append(p.submit(one, (y, gd)).result())
        print("WALL " + json.dumps(R[-1]), flush=True)
    json.dump(R, open(out, "w"), indent=1); print("OA_WALLCHECK_DONE yards %d not_testable %d" % (len(R), sum(not r["testable"] for r in R)), flush=True)
