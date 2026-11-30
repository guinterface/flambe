"""Generator: oa_regen_v2.py from oa_regen_v1.py 3d571d07 (not changed). Lead 08:23 (a3): the data run goes in per-yard pieces, so recover() must resume like relabel():
recover_oa_one also writes its result row as <yard>__<id>.json beside the part (atomic, after the npz); recover() skips an id whose npz and json both exist and loads that row.
relabel / test / every label path unchanged."""
import hashlib
N = __import__("os").environ.get("FLAMBE_ROOT", "/path/to/flambe") + "/research/01_docs/think_1129/f271_1129"; s = open(f"{N}/oa_regen_v1.py").read()
assert hashlib.md5(s.encode()).hexdigest()[:8] == "3d571d07", "v1 md5"
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:90], s.count(a)); return s.replace(a, b)
s = rep(s, '"""F278 (b), Direction C169', '"""v2 (Lead 08:23 (a3); made by mk_oa_regen_v2.py from oa_regen_v1.py 3d571d07): recover() resumes per flight (row json beside each part), for the per-yard\ndata pieces. Nothing else changed. v1 docstring:\nF278 (b), Direction C169')
old = ('    res = {"id": sid, "yard": yard, "frames": len(XS), "landed": k_land is not None, "contact": first_c is not None, "success": k_land is not None and first_c is None,\n')
if s.count(old) == 0:
    old = '    return {"id": sid, "yard": yard, "frames": len(XS), "landed": k_land is not None, "contact": first_c is not None, "success": k_land is not None and first_c is None,\n            "first_prefix_k": getattr(sh, "_oa_first", None), "known_share": round(float(kn.mean()), 4) if len(kn) else None, "_arr": None if PD is not None else out}\n'
    new = ('    row = {"id": sid, "yard": yard, "frames": len(XS), "landed": k_land is not None, "contact": first_c is not None, "success": k_land is not None and first_c is None,\n'
           '           "first_prefix_k": getattr(sh, "_oa_first", None), "known_share": round(float(kn.mean()), 4) if len(kn) else None}\n'
           '    if PD is not None: q = f"{PD}/{yard}__{sid}.json"; json.dump(row, open(q[:-5] + ".tmp.json", "w"), default=int); os.replace(q[:-5] + ".tmp.json", q)   # v2: row beside the part\n'
           '    return dict(row, _arr=None if PD is not None else out)\n')
    s = rep(s, old, new)
old2 = '        J = [i for i in J if not os.path.exists(f"{PD}/{y}__{i}.npz")] + [i for i in J if os.path.exists(f"{PD}/{y}__{i}.npz")]\n        if not J: continue\n'
new2 = ('        isdone = lambda i: os.path.exists(f"{PD}/{y}__{i}.npz") and os.path.exists(f"{PD}/{y}__{i}.json")   # v2: resume\n'
        '        res += [json.load(open(f"{PD}/{y}__{i}.json")) for i in J if isdone(i)]; J = [i for i in J if not isdone(i)]\n        if not J: continue\n')
s = rep(s, old2, new2)
s = rep(s, '"flights": [{k: v for k, v in r.items() if k != "_arr"} for r in res]}', '"flights": [{k: v for k, v in r.items() if k != "_arr"} for r in res]}   # v2: resumed rows included')
open(f"{N}/oa_regen_v2.py", "w").write(s)
