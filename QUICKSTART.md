# Quickstart: one new-yard scoring of one model on one yard

This reproduces one row of the new-yard test: one trained policy flown from the 50 test starts of one new yard, scored with the project's success rule. It uses the scripts in this repository plus two external projects and data that are not included (listed under Requirements).

## Requirements (not in this repository)
- **External code:** [FiGS-Standalone](https://github.com/madang6/FiGS-Standalone) (the Gaussian-splat simulator and renderer) and [SousVide](https://github.com/StanfordMSL/SousVide), both GPL-3.0. Install both into one Python 3.10 environment (or container) with PyTorch + CUDA, nerfstudio, gsplat, acados and the Hugging Face DINOv2-small weights. Splat rendering needs one CUDA GPU (we used NVIDIA L40S, 48 GB; one scoring needs about 24 GB).
- **Yard data** under `$FLAMBE_YARDS/yards/<yard>/`: `goals.json`, `survey.json`, `recon/truth.npz`, `recon/collider.glb`, and the yard's trained splat (FiGS workspace output, `step-000029999`).
- **Test-protocol data** under `$FLAMBE_GATE2/<yard>/`: `starts.json` (the 400 starts of the yard) and `expert.json` (the expert's flight on each start; the policy's time budget is 1.5 x the expert's time).
- **A trained policy checkpoint**, e.g. the drone-relative policy `student_s0_dag.pt`.
- **The test-id file:** `{"<yard>": [50 start ids]}`. The 50 ids are spread evenly over the yard's expert-successful test starts. The new-yard test uses `ids_n50_<yard>_d4.json`.

## Environment variables (as in the main README)
```bash
export FLAMBE_ROOT=/path/to/flambe            # this repository
export FLAMBE_YARDS=$FLAMBE_ROOT/synth_yards  # yard data (default)
export FLAMBE_GATE2=/path/to/gate2            # test-protocol data (starts.json / expert.json per yard)
export FLAMBE_TERRA=/path/to/terra            # where FiGS-Standalone and SousVide are checked out
```

## Scoring module
- The new-yard scorings use the flight loop with track logging (`KEEP_TRACKS` keeps every flight's track, `LOG_CMD` saves the commands), not the plain `common/gate2_multi.py`.
- That loop is `eval/gate2_multi_kt_gc.py`. Make it the module imported as `gate2_multi`:
```bash
mkdir -p $FLAMBE_ROOT/run_eval && cp $FLAMBE_ROOT/eval/gate2_multi_kt_gc.py $FLAMBE_ROOT/run_eval/gate2_multi.py
export PYTHONPATH=$FLAMBE_ROOT/run_eval:$FLAMBE_ROOT/common:$FLAMBE_TERRA/SousVide_official/src:$FLAMBE_TERRA/FiGS-Standalone/src
```
  (The copy keeps the repository-root paths: inside `run_eval/` its REPO_ROOT is still `$FLAMBE_ROOT`, and the FLAMBE_* variables above override it.)

## The command (one model, one yard)
```bash
YARD=syn_208
SEED=0 KEEP_TRACKS=1 LOG_CMD=1 python3 $FLAMBE_ROOT/policy/lead_g2_dagger_78v13j_st.py check \
    $FLAMBE_GATE2  /path/to/student_s0_dag.pt  ids_n50_${YARD}_d4.json  out/eval_${YARD}  8
```
- Arguments: `check <gate2 dir> <checkpoint> <ids json> <out dir> [processes]`.
- `SEED` is the training seed of the checkpoint (0, 1 or 2).
- The command is the same one the project's scoring launcher runs inside its container (one container per model and yard, 8 worker processes).
- Flights are repeatable to floating-point rounding; flights in one process share the integrator's warm start.

## Expected output
- `out/eval_${YARD}/eval_${YARD}.json`: `{"ckpt", "yard", "flights": [...]}`, one record per start (50). Each record holds `outcome` (success / contact / overshoot / timeout), `success`, `t_success`, `t_contact`, `closest_m`, `min_clearance_m`, `budget_s`, `flown_s`.
- `out/eval_${YARD}/tracks_${YARD}/<id>.npz`: per flight `T`, `P`, `V`, `clr`, `X` (states) and `GC` (the commands sent to the controller).
- **The line to check** in the console log:
  ```
  [g2 check] syn_208: 50 test starts {'success': ..., 'contact': ..., 'overshoot': ..., 'timeout': ...} (... s)
  ```
  followed by `R78_CHECK <checkpoint>: 50 starts {...}`. The `success` count is the landings (the project's success rule, `common/score.py`).
- The arrival measure (A2) is computed from the tracks by `search_supervision/analysis/a2_pairs_v1.py` (rule: within 0.5 m of the land point horizontally, horizontal speed below 0.2 m/s, at most 1.5 m above the land point, for 10 consecutive steps before any contact and at least 3 s before the budget ends).

## Facing starts (the current test)
- To fly the same ids from the facing heading (start yaw = bearing to the door), use the yard's facing `starts.json` from `search_supervision/eval/mk_facing_v1.py` in place of `$FLAMBE_GATE2/<yard>/starts.json`.
- Only the `yaw` field differs. Ids, positions and budgets are unchanged.
