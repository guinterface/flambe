# search_supervision sanitize log

Placeholders: `${FLAMBE_ROOT}` (= the flambe repo root), `${FLAMBE_SCRATCH}`, `${FLAMBE_DATA}`, `${HOME}`, `${TMPDIR}`. In Python, path variables passed to open() use
`__import__("os").environ.get("FLAMBE_ROOT", "/path/to/flambe")` (single-expression form, so no import line was added); placeholders inside Python strings that are
shell text written into generated launchers stay literal `${...}`. Every .py copy passes ast.parse, every .sh copy passes bash -n.

## Per file

### relabel/lead_s4_relabel_v2.py
- no substitutions (no user paths, names, keys or notifier calls found)

### relabel/build_s4sm_flags_v2.py
- internal reviewer-agent name -> 'Reviewer 1': 2

### relabel/oa_regen_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### relabel/oa_regen_v2.py
- no substitutions (no user paths, names, keys or notifier calls found)

### relabel/mk_oa_regen_v2.py
- absolute path variable used with open() (`N = "project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1

### relabel/t1rec_v2_check.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### relabel/run_regen_test_v1.sh
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 3

### relabel/run_regen_data_v2.sh
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 2
- absolute `data/<user>` -> `${FLAMBE_DATA}`: 2

### relabel/run_regen_pieces_v1.sh
- internal notifier binary call `home/<user>/.local/bin/<notifier> send` -> `notify`: 1
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 2
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 1
- absolute `data/<user>` -> `${FLAMBE_DATA}`: 1
- reviewer-agent prefix in a flag-file name -> `REVIEWER1_`: 3
- internal reviewer-agent name -> 'Reviewer 1': 3
- inserted line 2: notify() { :; } (no-op, replaces the internal notifier): 1

### relabel/oawm_subsample_v1.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### teacher/oa_expert_v3.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### teacher/oa_expert_v4.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### teacher/mk_oa_expert_v4.py
- absolute path variable used with open() (`N = "project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1

### teacher/oa_gates_v4.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### teacher/oa_gates_v5.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### teacher/oa_gates_v6.py
- internal reviewer-agent name -> 'Reviewer 1': 2

### teacher/mk_gates_v6.py
- absolute path variable used with open() (`N = 'project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1
- internal reviewer-agent name -> 'Reviewer 1': 2

### teacher/run_gates_v6.sh
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 3

### teacher/run_g41_v4.sh
- internal notifier binary call `home/<user>/.local/bin/<notifier> send` -> `notify`: 2
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 2
- internal reviewer-agent name -> 'Reviewer 1': 4
- inserted line 2: notify() { :; } (no-op, replaces the internal notifier): 1

### teacher/oa_wallcheck_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### teacher/run_wallcheck_v1.sh
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 4

### teacher/lead_g2_dagger_78v13o_s4s_v2.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### teacher/lead_g2_dagger_78v13o_s4scm_v1.py
- internal reviewer-agent name -> 'Reviewer 1': 2

### teacher/lead_lineh_s4s_anycard_v4.sh
- internal mail-notifier shell function (2 notifier sends) -> `notify() { :; }`: 1
- call of the internal notifier function -> `notify "...`: 3
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 4
- internal reviewer-agent name -> 'Reviewer 1': 6

### teacher/lead_lineh_s4scm_anycard_v1.sh
- internal mail-notifier shell function (2 notifier sends) -> `notify() { :; }`: 1
- call of the internal notifier function -> `notify "...`: 3
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 6
- internal reviewer-agent name -> 'Reviewer 1': 6

### teacher/lead_lineh_s4scm_anycard_v2.sh
- internal mail-notifier shell function (2 notifier sends) -> `notify() { :; }`: 1
- call of the internal notifier function -> `notify "...`: 3
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 6
- internal reviewer-agent name -> 'Reviewer 1': 6

### teacher/mk_lineh_s4scm_v2.py
- absolute path variable used with open() (`R = 'project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 1
- internal reviewer-agent name -> 'Reviewer 1': 1

### baselines/ds_detect_v1.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### baselines/ds_search_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### baselines/test_ds_search_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### baselines/ds_fly_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### baselines/test_ds_fly_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### baselines/ds_g0_list_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### baselines/ds_g0_owl_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### baselines/mk_ds_g0_v1.py
- absolute path variable used with open() (`R = "project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1
- call of the internal notifier inside generated shell text -> `notify \"...`: 4
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 1
- internal reviewer-agent name -> 'Reviewer 1': 1

### baselines/bc_g0_v1.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### baselines/gate2_multi_kt_gc_c1.py
- internal reviewer-agent name -> 'Reviewer 1': 2

### baselines/mk_kt_gc_c1_v1.py
- absolute path variable used with open() (`S = "project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1
- absolute path variable used with open() (`open("project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1

### baselines/test_c1_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### baselines/lead_ds_g0_anycard_v1.sh
- internal mail-notifier shell function (2 notifier sends) -> `notify() { :; }`: 1
- call of the internal notifier function -> `notify "...`: 3
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 3
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 3
- user-name literal in `[ "$o" = <user> ]` -> `[ "$o" = "$(id -un)" ]`: 1
- internal reviewer-agent name -> 'Reviewer 1': 7

### eval/f88_render_a2_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### eval/mk_s4sb_sheets_v1.py
- absolute path variable used with open() (`R = "project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1
- call of the internal notifier inside generated shell text -> `notify \"...`: 2
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1

### eval/lead_ny_s4sb_sheets_anycard_v1.sh
- internal mail-notifier shell function (2 notifier sends) -> `notify() { :; }`: 1
- call of the internal notifier function -> `notify "...`: 3
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 3
- absolute `scratch/<user>` -> `${FLAMBE_SCRATCH}`: 2
- user-name literal in `[ "$o" = <user> ]` -> `[ "$o" = "$(id -un)" ]`: 1
- internal reviewer-agent name -> 'Reviewer 1': 6

### analysis/pointing30_v1.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### analysis/f272_split_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### analysis/s4s0_why_v1.py
- no substitutions (no user paths, names, keys or notifier calls found)

### analysis/a2_pairs_v1.py
- internal reviewer-agent name -> 'Reviewer 1': 1

### chain/mk_chain_v26o_v12.py
- absolute path variable used with open() (`R = "project/<user>/flambe...`) -> os.environ FLAMBE_ROOT expression (default /path/to/flambe): 1
- absolute `project/<user>/flambe` -> `${FLAMBE_ROOT}`: 1

### chain/hash_scan_v2.py
- no substitutions (no user paths, names, keys or notifier calls found)

## Files not found

- relabel: `${FLAMBE_ROOT}/research/01_docs/think_1129/f253_1129/lead_s4_relabel_v2.py` does not exist, and no lead_s4_relabel_v2.py exists anywhere under think_1129.
  Staged instead from `${FLAMBE_ROOT}/research/01_docs/think_1128/f253_1128/lead_s4_relabel_v2.py` (the F253 dir is dated 11-28; the s4s launchers mount its sibling full_v1).
- Everything else was found at the given path. build_s4sm_flags_v2.py was in f273_1129 as expected.

## Unsure / notes

- The absolute `project/<user>/flambe_yards_f140` (a sibling of the repo, not inside it) became `${FLAMBE_ROOT}_yards_f140` by prefix substitution. In bash this expands to the same
  sibling path; a public reader needs that directory next to the repo root.
- Docker mounts of the form `-v <scratch>/<user>/flambe_yards:<scratch>/<user>/flambe_yards` were substituted on both sides, so the in-container path also becomes
  `${FLAMBE_SCRATCH}/flambe_yards` (expanded by the host shell). Behaviour is the same as long as nothing inside the container hard-codes the old path.
- The internal reviewer-agent name ( in comments, log text and notifier recipients) became 'Reviewer 1'; the flag file `<AGENT>1_READ_REGEN_TESTS` in
  run_regen_pieces_v1.sh became `REVIEWER1_READ_REGEN_TESTS` (only that script reads and names it). FLAMBE-Lead (agent name) was kept.
- The labon() lab-usage check compared GPU process owners against the literal user name; it now compares against `$(id -un)` (same meaning for whoever runs it).
- Notifier: the internal mail-notifier functions and calls became `notify() { :; }`; run_regen_pieces_v1.sh and run_g41_v4.sh got that one-line definition inserted
  as line 2. The generators mk_ds_g0_v1.py and mk_s4sb_sheets_v1.py write launchers, so the notifier calls inside their strings became `notify ...`; their prefix patterns
  therefore now match the sanitized form of their (unstaged) source launchers, not the originals.
- Generators (mk_*.py) assert md5 values of their source files. Those md5s are of the ORIGINAL, unsanitized sources, so a generator rerun against sanitized copies will
  fail its assert. Kept unchanged as provenance; same for md5 pins inside the launchers (chk lines) and the md5 values in docstrings.
- Remaining grep hits are deliberate: `/data/utils/data_utils.py` is the nerfstudio library path inside the container (a mount target, not a user path), and
  'token(s)' are ViT/transformer tokens and a shell-token word in hash_scan_v2.py, not credentials. No keys, tokens, passwords, email addresses or Slack strings were found.
- No other lab-member user names were found in the sources (searched for the named lab-member ids and for user-name comparisons such as `ps -o user`).
- The two trainers read their own source to list env keys (ENVK in train()); only docstring text changed there (agent name -> 'Reviewer 1'), so the env-key set is unchanged.

## eval/mk_facing_v1.py (added by the worker after the stage)
- "Crab 1" -> "Reviewer 1" (2). No paths needed changing (container paths only).

## ../eval/gate2_multi_kt_gc.py (repository root eval/; staged as _to_repo_root_eval/gate2_multi_kt_gc.py)
- `Crab 1` -> `Reviewer 1` (2)
- `Path("/workspace/FiGS-Standalone/3dgs/workspace")` -> `Path(os.path.join(FLAMBE_TERRA, "FiGS-Standalone", "3dgs", "workspace"))` (1)
- `open("/workspace/FiGS-Standalone/configs/frame/carl.json")` -> `open(os.path.join(FLAMBE_TERRA, "FiGS-Standalone", "configs", "frame", "carl.json"))` (1)
- `score.SY = "/workspace/synth_yards"` -> `score.SY = FLAMBE_YARDS` (1)
- `sys.path.insert(0, "/workspace/terra/s10")` -> `sys.path[:0] = [*LOCAL_MODULE_PATHS, os.path.join(FLAMBE_TERRA, "s10")]` (2)
- added after the module's own sys.path line: the public-repo path block of common/gate2_multi.py (REPO_ROOT, FLAMBE_ROOT, FLAMBE_YARDS, FLAMBE_TERRA, FLAMBE_GATE2, LOCAL_MODULE_PATHS)
- Left as is: 2 docstring lines naming the container path /workspace/terra/flambe_eval/gate2_multi.py (a mount target, not a user path).
- Must live at the repository root eval/: REPO_ROOT is the parent of its own folder.
