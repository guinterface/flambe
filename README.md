# FLAMBE: Flight via Learned Active Monocular Bearing Estimation

In FLAMBE, we study how a drone can find and land at the front door of an unseen house when it flies without GPS, a map or the door coordinates and its inputs are limited to one forward camera and onboard estimates of body velocity and yaw rate. A camera policy is trained by imitation of an expert that has access to the yard geometry and door location, and because the set of scanned building entrances is small, the transfer study is conducted on 41 generated training yards and 8 held-out yards, which the simulator renders as Gaussian splats at the drone's camera pose during closed-loop flight. In the earlier test, in which the starting headings were spread around the circle, the policies that command velocity in the drone's own frame arrived at the door on 50, 33 and 57 of 400 starts across three trainings, compared with 4, 6 and 4 for the policies that command it in the compass frame, with most drone-relative arrivals coming from starts in which the door was out of view in the first camera frame. Because the expert's yaw label points toward the door even on the 43.1% of demonstration steps where something blocks the line of sight, we also trained a student on a line-of-sight label, which pointed toward the hidden door less often but saw the door on fewer flights and arrived on 28 of 400 starts, compared with 50 for the corresponding original-label training.

![One start on a new yard, top-down](media/fig_yard_topdown.png)

*The expert route and both policies from one earlier-test start on a new yard, on which the drone-relative policy reaches the door and the compass policy does not. The side panels show the scene from the flight's own poses, as the policy's camera saw it. The top view is drawn from the yard's ground-truth geometry (north to the right).*

![The student policy](media/fig_architecture.png)

*Each of the four camera frames is encoded by a frozen DINOv2 ViT-S/14, and from a shared layer a concept head predicts geometric targets for the current frame while a policy head outputs a chunk of future actions. The privileged expert labels both heads during training.*

## Contents

1. [Reconstructed real scenes](#1-reconstructed-real-scenes)
2. [Generated yards and policy](#2-generated-yards-and-policy)
3. [Results on new yards](#3-results-on-new-yards)
4. [Expert labels and visibility](#4-expert-labels-and-visibility)
5. [Policy variants](#5-policy-variants)
6. [Line-of-sight yaw labels](#6-line-of-sight-yaw-labels)
7. [Limits](#7-limits)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [Status and dependencies](#status-and-dependencies)
- [License](#license)

## 1. Reconstructed real scenes

For the reconstructed real-scene flight tests, we use Gaussian splats of scanned building entrances, which are the project's only scenes built from captured data. In a door-target flight, the camera could see the building at 1.0 s, when the entrance was still outside its field of view, and the door came into view by 1.65 s. In a chair-target flight, the chair was outside the field of view at 0.25 s.

When we evaluated the geometric controller on a chair target across three scenes with 36 starts each, it reached the target on 35 of the 66 flights that saw the chair at least once and on 0 of the 42 that never saw it. In a zero-shot evaluation on a held-out scene, the controller equipped with an open-vocabulary detector (OWL-ViT) and monocular depth (Depth Anything V2) reached the chair on 27 of 72 starts, compared with 0 of 72 without the detector.

For one camera policy trained without goal input, the validation loss decreased from 0.00347 to 0.00204 between epochs 30 and 60, over which time the number of flights that braked near the door fell from 21 of 30 to 0 of 36. When we evaluated a goal-conditioned policy across five scenes, the checkpoint with the lowest validation loss performed best on one of the five scenes by mean closest distance to the door, including flights with contacts. For subsequent policy selection and comparison, we use closed-loop flights.

## 2. Generated yards and policy

We generate yards in Blender, giving each yard its own house, lot, vegetation, materials and door placement before reconstructing the rendered yard as a Gaussian splat. With access to the yard geometry and door pose, the expert plans and flies a collision-free route for each demonstration.

![The privileged-state expert flying through a simulated yard](media/expert.gif)

We train the student with DAgger, using the expert to label the states the student visits during flight. At test time, the student receives four camera frames covering the last 1.5 s, along with its body velocity and yaw rate.

In the method figure at the top of this page, the frames at left show the splat renders the policy received, each encoded by a frozen DINOv2 ViT-S/14. From a shared layer, the concept head predicts 17 geometric targets for the current frame, including the door direction, distance and visibility, as well as a coarse depth grid. The policy head outputs a chunk of 20 future actions with five values per action, comprising forward and lateral velocity, height offset, yaw error and a descent flag. The privileged expert labels both heads during training.

We train on 41 yards and evaluate on the same 50 fixed starts per yard on 8 held-out yards excluded from training and tuning. We count an arrival if, before any contact and at least 3 s before the time budget expires, the drone spends 0.5 s within 0.5 m of the landing point in front of the door while staying below 1.5 m above it and slower than 0.2 m/s. To verify the arrivals, we recompute counts from stored flights with a scorer independent of the training code and inspect the frames from the arrivals.

## 3. Results on new yards

For the facing-start test, we retain the same 8 held-out yards and 400 start positions and evaluate the same policies with the drone initially facing the door, as it usually would in deployment. We turn most starting headings toward the door and retain the earlier heading for some starts, with the main result based on the 175 starts that face the door with a clear line of sight. The other 225 are harder search starts, in which the house, vegetation or another object blocks that line of sight.

In the earlier test, we spread the headings around the circle, placing the door behind the drone on 199 of 400 starts, to its side on 122, in front but blocked on 49, and in view on 30. On these starts, we compared policies whose only difference was the frame of the velocity command, either compass (north, east) or drone-relative (forward, left).

| command frame | training 1 | training 2 | training 3 |
|---|---|---|---|
| compass | 4 / 400 | 6 / 400 | 4 / 400 |
| drone-relative | 50 / 400 | 33 / 400 | 57 / 400 |

Across those starts, the drone-relative policy gained an average of 42 arrivals per training (Welch p = 0.027), with more arrivals on 7 of the 8 yards. When we applied the stricter rule requiring a held landing at the door, the compass trainings landed on 0, 0 and 0 of 400 starts, and the drone-relative trainings landed on 12, 10 and 20 of 400.

![Per-training results on 8 new yards](media/fig_per_training.png)

*(a) Arrivals. (b) Blind pointing, measured as the share of steps where something blocks the line of sight to the door on which the camera points within 30 degrees of it. (c) Arrivals on the 199 starts with the door behind the drone. Dots show individual trainings and lines show means of three for the original-label policies. The right column, ‘sight.’, shows the line-of-sight training.*

The top-down view at the top of this page follows the expert route and both policies from an earlier-test start in which the drone faces away from the house and the camera sees only nearby vegetation. This is one of the 50 of 400 on which the drone-relative policy (training 1) arrives and the compass policy (training 1) does not, with the reverse occurring on 4 starts. Of the drone-relative landings, this one requires the largest turn from the starting heading to the door, at 169 degrees.

In that figure, the side panels at t = 6.0, 9.0 and 19.0 s are rendered from the same scene at the flight's own poses, as the policy's camera saw them, with the house in view and the door hidden. The last panel is the frame stored from the flight at the door (t = 35.5 s).

| drone-relative | compass frame |
|---|---|
| ![drone-relative policy reaches the door](media/body_syn_208_g170.gif) | ![compass-frame policy from the same start](media/lh_syn_208_g170.gif) |

We evaluated both policies from all 50 starts on that yard, and the overhead view compares the routes they took across it.

![All 50 flights on new yard syn_208, drone-relative against compass frame](media/overhead_syn_208_body_vs_lh.png)

When we group the earlier-test starts by the door's position at the first step, the drone-relative policy averages an arrival rate of about 10 to 14% in each class, while the compass policy stays between 0 and 3%. Most drone-relative arrivals come from the 370 of the 400 starts with the door out of view in the first camera frame (outside the frame or blocked).

![Arrival rate by where the door is at the first step](media/fig_start_class.png)

We evaluated the policies on 359 starts in rotated copies of yards with the door facing a bearing absent from the training doors, where one drone-relative training arrived 57 times and the corresponding compass training arrived 0 times. Across the six other turned copies and the unturned original, the drone-relative policy arrived on 133 of 833 starts and the compass policy arrived on 4, all 4 on the unturned original.

| drone-relative, turned copy | compass frame, same start |
|---|---|
| ![drone-relative policy on a turned copy of a training-family yard](media/rot_body_syn_001_rot180_v2s0_003.gif) | ![compass-frame policy from the same start](media/rot_lh_syn_001_rot180_v2s0_003.gif) |

On 800 held-out starts in the training yards, the compass trainings arrived on 415 and 260 starts, compared with 190 and 79 for the drone-relative trainings. When we evaluated compass policies on the same 650 starts across 13 yards, the policy trained on those yards arrived on 313 starts, whereas the same recipe trained on 10 other yards arrived on 15. The number of training yards does not explain this gap, because on the 3 yards that both policies trained on, the 10-yard policy was not worse (115 against 102 of 150 starts, p = 0.085).

## 4. Expert labels and visibility

To assess the expert's labels before the door is visible, we cast a ray from the expert's camera to the door centre at each step of its demonstrations (about 5.4 million) and check the field of view. The door is out of view on 55.7% of steps, with the line of sight blocked on 43.1% of steps. The house itself accounts for about 36% of all steps, trees for 2.5%, and fences and other objects for 4.9%. On a further 7.8% of steps the door is above or below the frame, and on 4.7% it is behind or beside the drone. Because the expert uses the door pose without checking line of sight, its yaw label points toward the door on all these steps.

![The expert's yaw label against the door bearing and the line-of-sight label on one demonstration](media/fig_expert_yaw.png)

*In the demonstration with the longest stretch in which the house hides the door before it is seen (rank 1 of 616 flights on four yards), the expert label in black tracks the door bearing in gold throughout that stretch. The line-of-sight label in green (section 6) follows the route until there is a clear line of sight from the drone to the door.*

When we evaluated the students trained with these labels on the earlier test, they too pointed toward the door on steps where something blocked the line of sight to it. The compass students did so on 54%, 52% and 50% of those steps and the drone-relative students on 39%, 37% and 40%, compared with 17% for a heading independent of the door.

## 5. Policy variants

To evaluate which changes help the policy transfer to new yards, we keep the architecture the same across variants. For the input-removal tests, we use the compass-frame policy from training 1 without retraining and evaluate it on an earlier stepped test of 472 starts on four held-out yards, at distances from 2 m to the full yard distance.

![Inputs removed at test time: landings and approaches on the stepped test](media/fig_input_removal.png)

*Each input-removal run omits one input for the stepped test of 472 starts on 4 earlier held-out yards. Panel (a) shows landings, and panel (b) shows flights that came within 1.5 m of the landing point. Open markers show the policy with all inputs.*

| variant | result |
|---|---|
| compass vs drone-relative command | new yards 4/6/4 vs 50/33/57 of 400 |
| past frames removed | landings 13 vs 15 of 472 |
| state input removed | landings 2 vs 15 of 472 |
| concept predictions replaced by their training mean | landings 1 vs 15; flights within 1.5 m of the door 161 vs 158 |
| extra DAgger round on the student's own near-door flights | training-yard landings 51 vs 36 of 197; held-out-yard landings 7 vs 15 of 472, inside the gap between two trainings of the base recipe (15 vs 2) |
| compass policy trained on 10 other yards vs on these 13 yards | 15 vs 313 of 650 starts |
| a teacher designed to be easier to follow | worse on training yards (248 vs 415 of 800) |
| forward model of the camera given a command | predicts the door's future bearing and distance better than the same model given shuffled commands (skill gap 0.03 to 0.05), below the 0.10 criterion set beforehand |
| frozen CLIPSeg door heat map as an extra input | flown; its counts could not be recounted from stored files, so no number is given |

When we replace the concept predictions with their training mean, the student still approaches the door, although it rarely completes the landing. Contacts were frequent on the earlier new-yard test, with 236, 223 and 213 of 400 compass flights touching something, along with 307, 270 and 333 of 400 drone-relative flights.

## 6. Line-of-sight yaw labels

Because the expert's original yaw label can point through walls, we test whether a line-of-sight label changes how the student searches. During cruise the new label points along the expert route at a position 3 m ahead until at least 2 of 9 points on the door have a clear ray from the drone's position through the occupancy grid for 5 frames, regardless of heading. After that the label points toward the door, while approach and descent keep the original labels. This changes the yaw target on 49% of frames and keeps the routes, states, images and all other labels fixed.

Before comparing the drone-relative recipes on the same 400 earlier-test starts, we set criteria requiring at least a 10 percentage point reduction in blind pointing and either at least 13 more flights out of 400 seeing the door or a median time to first sighting at least 20% earlier. The criteria also require at least 13 more arrivals, evaluated by start class, and the comparison calls for two trainings before drawing a conclusion.

In the first training on the line-of-sight labels, blind pointing fell from 0.39 to 0.22, while the student saw the door on 170 of 400 flights compared with 248 of 400 for the corresponding original-label training. The student arrived on 28 of 400 compared with 50 of 400, with 20 gains and 42 losses on the paired starts (p = 0.007), placing its arrival count below the range of 33 to 57 across the three original-label trainings.

Among the 370 starts where the door was not visible in the first camera frame (outside the frame or blocked), the student scanned 6.3 of 12 heading bins before it first saw the door, compared with 5.1–5.6 bins across the original-label trainings. Although blind pointing on those starts fell to 0.22 from 0.37–0.42, the student saw the door on 140 starts compared with 197–218, and the reason for the lower sighting count remains open.

## 7. Limits

We have conducted all flights to date in simulation, using one generator family of yards and a small set of reconstructed real scenes. On the earlier new-yard test, arrival rates were 8 to 14% for the drone-relative policy and 1 to 1.5% for the compass policy, with fewer landings and frequent contacts. Both policies receive body velocity and yaw rate alongside the camera images.

For the expert that searches unexplored space using only what the camera has seen, we have checked whether moving the door changes its behavior. The check is possible on 37 of the 41 yards, and on the 10 of those 37 checked so far, the expert's behavior stayed the same when the door was moved.

Status: simulation study in progress; the facing-start test, further trainings and the observation-aware expert are being run.

## Quick start

The quickstart reproduces one row of the new-yard test, in which one trained policy is flown from the 50 test starts of one new yard and scored with the project's success rule. It relies on the two external projects listed under [Status and dependencies](#status-and-dependencies), on yard and test-protocol data that are not included in the repository, and on the scoring loop with track logging, all of which are set up as described in [QUICKSTART.md](QUICKSTART.md). Once these are in place, one model is scored on one yard with a single command:

```bash
YARD=syn_208
SEED=0 KEEP_TRACKS=1 LOG_CMD=1 python3 $FLAMBE_ROOT/policy/lead_g2_dagger_78v13j_st.py check \
    $FLAMBE_GATE2  /path/to/student_s0_dag.pt  ids_n50_${YARD}_d4.json  out/eval_${YARD}  8
```

## Repository layout

| Directory | Contents |
| --- | --- |
| [`yards/`](yards/) | Blender yard and house generator, including `yardgen/`, `yardgen_v2.py`, `audit_yards.py`, and `preview_sheet.py`. |
| [`expert/`](expert/) | Privileged-state expert and goal specifications. |
| [`policy/`](policy/) | DAgger camera student and expert relabelling. |
| [`eval/`](eval/) | Door-reach and off-axis evaluation, scoring, and the launcher script, including `gate2_multi_kt_gc.py`, the scoring loop with track logging used for the new-yard scorings. |
| [`common/`](common/) | Shared helpers: yard loading, the base expert, students, scoring and collision checks. |
| [`search_supervision/`](search_supervision/) | Code for the search-supervision experiments: `relabel/` (line-of-sight yaw labels, concept-mask flags, observation-aware relabelling), `teacher/` (the trainers, the observation-aware expert and its checks), `baselines/` (detect-then-search and the commit-then-descend rule), `eval/` (facing-start sets and frame sheets), `analysis/` (scoring and turning analyses) and `chain/` (the run scheduler's generator), with a manifest ([`MANIFEST.md`](search_supervision/MANIFEST.md)) and a log of the path substitutions made for publication ([`SANITIZE_LOG.md`](search_supervision/SANITIZE_LOG.md)). |

## Citation

```bibtex
@misc{flambe2026,
  title        = {When Does Privileged Supervision Impair Aerial Search?},
  author       = {FLAMBE authors},
  year         = {2026},
  howpublished = {\url{https://github.com/guinterface/flambe}}
}
```

## Status and dependencies

We keep the code for the experiments added on 30 November in [`search_supervision/`](search_supervision/), alongside a manifest ([`MANIFEST.md`](search_supervision/MANIFEST.md)) that lists each file, what it does and which result it backs, and a log of the path substitutions made for publication ([`SANITIZE_LOG.md`](search_supervision/SANITIZE_LOG.md)). The directory includes `relabel/` (line-of-sight yaw labels, concept-mask flags, observation-aware relabelling), `teacher/` (the trainers, the observation-aware expert and its checks), `baselines/` (detect-then-search and the commit-then-descend rule), `eval/` (facing-start sets and frame sheets), `analysis/` (scoring and turning analyses) and `chain/` (the run scheduler's generator).

FLAMBE is an active research project whose repository contains research-grade code for simulation only, with the helper modules shared by the expert, policy and evaluation code in `common/`. Running the code requires the generated splat yards and the two external projects below.

We use two external dependencies that are not included in the repository, the splat simulator [FiGS-Standalone](https://github.com/madang6/FiGS-Standalone) (GPL-3.0) and [SousVide](https://github.com/StanfordMSL/SousVide) (GPL-3.0). Parts of the policy and scoring code build on the image features and data layout of SousVide. Point `FLAMBE_TERRA` at the directory containing the `FiGS-Standalone` checkout, which the scripts look for under `$FLAMBE_TERRA/FiGS-Standalone`.

| Variable | Path |
| --- | --- |
| `FLAMBE_ROOT` | FLAMBE repository root. |
| `FLAMBE_YARDS` | Root directory for generated yard data, defaulting to `$FLAMBE_ROOT/synth_yards`. |
| `MARBLE_ASSETS` | Asset directory used by the Blender yard generator, defaulting to `$FLAMBE_ROOT/marble_worlds/assets`. |

## License

[GPL-3.0](LICENSE). The code runs together with two GPL-3.0 projects, FiGS-Standalone and SousVide.
