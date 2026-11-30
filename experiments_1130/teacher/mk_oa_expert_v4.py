"""Generator: oa_expert_v4.py from oa_expert_v3.py (not changed). F278 (b) / Direction C169: adds observe() (the teacher's observation update with no control, for the student-prefix
replay of relabel_oa / recover_oa) and load() (puts a replayed observation state into a freshly built expert). decide_oa and every other v3 line are byte-unchanged."""
N = __import__("os").environ.get("FLAMBE_ROOT", "/path/to/flambe") + "/research/01_docs/think_1129/f271_1129"; s = open(f"{N}/oa_expert_v3.py").read()
doc = ('"""v4 (F278 (b), worker 11-30 07:4x; made by mk_oa_expert_v4.py from oa_expert_v3.py): adds observe(obj, x, k) = the see() + F245 sighting update of decide_oa for a state the\n'
       'teacher did not fly (no control, no stats), and load(ex, obj, k0) = a fresh expert gets obj\'s seen map and its sightings shifted by -k0 (decide_oa counts k from its own t, so\n'
       'the WIN test k - last stays the absolute step gap). Search state (target, route, blacklist, stuck counters) starts fresh in load(): a named limit. decide_oa unchanged. v3 docstring:\n')
assert s.startswith('"""'); s = doc + s[3:]
old = "    gv.DirectGoalExpert.decide = decide_oa\n    return decide_oa\n"; assert s.count(old) == 1
new = ("    def oa_init(self):   # v4: the per-object init of decide_oa, same fields\n"
       "        self._oa_seen = np.zeros(occ.shape[:2], bool); self._oa_last = None; self._oa_tgt = None; self._oa_route = None; self._oa_tk = 0; self._oa_black = set(); self._oa_first = None\n"
       "        self._oa_isfront = lambda ij: isfront(self, ij)\n\n"
       "    def observe(self, xcr, k):   # v4: decide_oa's observation lines only (see + sighting), no control, no _S\n"
       "        if not hasattr(self, \"_oa_seen\"): oa_init(self)\n"
       "        if all_seen: return\n"
       "        x = np.asarray(xcr, float); see(self, x)\n"
       "        if int(f245.classify(x[None], ctr, fg)[0]) == 0:\n"
       "            self._oa_last = k\n"
       "            if self._oa_first is None: self._oa_first = k\n\n"
       "    _API.update(init=oa_init, observe=observe)   # v4\n") + old
s = s.replace(old, new, 1)
old2 = "_S = {}\n"; assert s.count(old2) == 1
s = s.replace(old2, "_S = {}\n_API = {}   # v4\n", 1)
s += ("\nclass Shadow:   # v4: a bare object that carries a replayed observation state\n    pass\n\n"
      "def observe(obj, x, k): _API[\"observe\"](obj, x, k)   # v4\n\n"
      "def load(ex, obj, k0):   # v4: fresh search state; seen map copied; sightings shifted by -k0\n"
      "    _API[\"init\"](ex)\n"
      "    if hasattr(obj, \"_oa_seen\"):\n"
      "        ex._oa_seen = obj._oa_seen.copy(); ex._oa_last = None if obj._oa_last is None else obj._oa_last - k0; ex._oa_first = None if obj._oa_first is None else obj._oa_first - k0\n")
open(f"{N}/oa_expert_v4.py", "w").write(s)
