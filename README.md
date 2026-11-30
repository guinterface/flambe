# FLAMBE: Flight via Learned Active Monocular Bearing Estimation

I study how a drone can find and land at the front door of a house it has never seen, using one forward camera and its onboard estimates of body velocity and yaw rate. The drone flies without GPS, a map or the door coordinates, although the expert I use to train it knows the geometry of the yard and where the door is. By training a camera policy to imitate this expert and then flying it at new houses, I can examine which parts of the expert's behavior the policy learns and which of those carry over to new yards.

I began with Gaussian-splat reconstructions of scanned building entrances, and since I had few of those scenes, I generated yards to study transfer across 41 training yards and 8 held-out yards. In both cases the simulator renders the splat at the drone's camera pose during closed-loop flight.

## Contents

1. [Reconstructed real scenes](#1-reconstructed-real-scenes)
2. [Generated yards and policy](#2-generated-yards-and-policy)
3. [Results on new yards](#3-results-on-new-yards)
4. [Expert labels and visibility](#4-expert-labels-and-visibility)
5. [Policy variants](#5-policy-variants)
6. [Line-of-sight yaw labels](#6-line-of-sight-yaw-labels)
7. [Limits and planned work](#7-limits-and-planned-work)

## 1. Reconstructed real scenes

I first flew policies in Gaussian-splat reconstructions of scanned building entrances, which are the project's only scenes built from captured data. In a door-target flight, the building was visible at 1.0 s while the entrance was outside the camera's field of view, and the door came into view by 1.65 s. In a chair-target flight, the chair was outside the field of view at 0.25 s.

I flew the geometric controller toward a chair across three scenes with 36 starts each, and it reached the target on 35 of the 66 flights that saw the chair at least once and on 0 of the 42 that never saw it. When I added an open-vocabulary detector (OWL-ViT) and monocular depth (Depth Anything V2) and flew on a held-out scene zero-shot, the controller reached the chair on 27 of 72 starts, compared with 0 of 72 without the detector.

For one camera policy trained without goal input, validation loss fell from 0.00347 to 0.00204 between epochs 30 and 60, even as the number of flights that braked near the door fell from 21 of 30 to 0 of 36. I also flew a goal-conditioned policy on five scenes, and the checkpoint with the lowest validation loss performed best on one of the five when I compared mean closest distance to the door, including flights with contacts. Since then I have selected and compared policies using closed-loop flights.

## 2. Generated yards and policy

I generate yards in Blender, where each yard has its own house, lot, vegetation, materials and door placement, and reconstruct each rendered yard as a Gaussian splat. To produce the demonstrations, I give the expert the yard geometry and the door pose, which it uses to plan and fly a collision-free route.

![The privileged-state expert flying through a simulated yard](media/expert.gif)

I train the student with DAgger, so that the expert labels the states the student visits during flight. At test time the student receives four camera frames covering the last 1.5 s, along with its body velocity and yaw rate.

![The student policy](media/fig_architecture.png)

*The frames at left show the splat renders the policy received, each encoded by a frozen DINOv2 ViT-S/14. From a shared layer, the concept head predicts 17 geometric targets for the current frame, including the door direction, distance and visibility, as well as a coarse depth grid. The policy head outputs a chunk of 20 future actions with five values per action, comprising forward and lateral velocity, height offset, yaw error and a descent flag. I use the privileged expert to label both heads during training.*

I train on 41 yards and use the same 50 fixed starts per yard on 8 held-out yards that I excluded from training and tuning. I count an arrival if, before any contact and at least 3 s before the time budget expires, the drone spends 0.5 s within 0.5 m of the landing point in front of the door while staying below 1.5 m above it and slower than 0.2 m/s. I recompute the counts from stored flights with a scorer independent of the training code and inspect the frames from the arrivals.

## 3. Results on new yards

For the facing-start test I am keeping the same 8 held-out yards and 400 start positions, since I want to see how the same policies fly when the drone begins facing the door as it usually would in deployment. I am turning most starts toward the door and keeping the earlier heading for some. I will use the 175 starts that face the door with a clear line of sight for the main result and report alongside it the 225 harder search starts in which the house, vegetation or another object blocks that line of sight. Scoring begins on November 30, and I have no facing-start scores yet.

In the earlier test, the headings were spread around the circle, which put the door behind the drone on 199 of 400 starts, to its side on 122, in front but blocked on 49, and in view on 30. I used this test to compare policies that differed only in the frame of the velocity command, either compass (north, east) or drone-relative (forward, left).

| command frame | training 1 | training 2 | training 3 |
|---|---|---|---|
| compass | 4 / 400 | 6 / 400 | 4 / 400 |
| drone-relative | 50 / 400 | 33 / 400 | 57 / 400 |

On the earlier test, the drone-relative policy gained an average of 42 arrivals per training (Welch p = 0.027), with more arrivals on 7 of the 8 yards. When I used the stricter rule requiring a held landing at the door, the compass trainings landed on 0, 0 and 0 of 400 starts, and the drone-relative trainings landed on 12, 10 and 20 of 400.

![Per-training results on 8 new yards](media/fig_per_training.png)

*(a) Arrivals. (b) Blind pointing, measured as the share of steps where something blocks the line of sight to the door on which the camera points within 30 degrees of it. (c) Arrivals on the 199 starts with the door behind the drone. Dots show individual trainings and lines show means of three for the original-label policies. The right column, ‘sight.’, shows the line-of-sight training.*

I show the expert route and both policies from above for one earlier-test start in which the drone faces away from the house and the camera sees only nearby vegetation. This is one of the 50 of 400 starts on which the drone-relative policy (training 1) arrives and the compass policy (training 1) does not, while the reverse occurs on 4 starts. Of the drone-relative landings, this one requires the largest turn from the starting heading to the door, at 169 degrees.

![One start on a new yard, top-down](media/fig_yard_topdown.png)

*The side panels at t = 6.0, 9.0 and 19.0 s are rendered from the same scene at the flight's own poses, as the policy's camera saw them, with the house in view and the door hidden. The last panel is the frame stored from the flight at the door (t = 35.5 s).*

| drone-relative | compass frame |
|---|---|
| ![drone-relative policy reaches the door](media/body_syn_208_g170.gif) | ![compass-frame policy from the same start](media/lh_syn_208_g170.gif) |

I also flew both policies from all 50 starts on that yard, which makes it possible to compare their routes across the yard from above.

![All 50 flights on new yard syn_208, drone-relative against compass frame](media/overhead_syn_208_body_vs_lh.png)

When I group the earlier starts by the door's position at the first step, the drone-relative policy arrives at about 10 to 14% on average in each class, while the compass policy stays between 0 and 3%. Since the door starts outside the view on 370 of the 400 starts in this test, those starts account for most of the drone-relative arrivals.

![Arrival rate by where the door is at the first step](media/fig_start_class.png)

I also turned copies of yards so that the door faced a bearing absent from the training doors, and on those 359 starts one drone-relative training arrived 57 times while the corresponding compass training arrived 0 times. Across the six other turned copies and the unturned original, the drone-relative policy arrived on 133 of 833 starts and the compass policy arrived on 4, all 4 on the unturned original.

| drone-relative, turned copy | compass frame, same start |
|---|---|
| ![drone-relative policy on a turned copy of a training-family yard](media/rot_body_syn_001_rot180_v2s0_003.gif) | ![compass-frame policy from the same start](media/rot_lh_syn_001_rot180_v2s0_003.gif) |

On 800 held-out starts in the training yards, the compass trainings arrived on 415 and 260 starts, compared with 190 and 79 for the drone-relative trainings. I also evaluated compass policies on the same 650 starts across 13 yards, where the policy trained on those yards arrived on 313 and the same recipe trained on 10 other yards arrived on 15.

## 4. Expert labels and visibility

To see what the expert asks the policy to do before the door is visible, I cast a ray from the expert's camera to the door centre at each step of its demonstrations (about 5.4 million) and checked the field of view. The door is out of view on 55.7% of steps, with the line of sight blocked on 43.1% of steps. The house itself accounts for about 36% of all steps, trees for 2.5%, and fences and other objects for 4.9%. The door is above or below the frame on 7.8% of steps and behind or beside the drone on 4.7%, yet the expert's yaw label points toward the door on all these steps because it uses the door pose without checking line of sight.

![The expert's yaw label against the door bearing and the line-of-sight label on one demonstration](media/fig_expert_yaw.png)

*In the demonstration with the longest stretch in which the house hides the door before it is seen (rank 1 of 616 flights on four yards), the expert label in black tracks the door bearing in gold throughout that stretch. The line-of-sight label in green (section 6) follows the route until there is a clear line of sight from the drone to the door.*

On the earlier test, I found that students trained with these labels also pointed toward the door on steps where something blocks the line of sight to it. The compass students did so on 54%, 52% and 50% of those steps and the drone-relative students on 39%, 37% and 40%, compared with 17% for a heading independent of the door.

## 5. Policy variants

I used the same architecture for these variants to examine what helped the policy transfer to new yards. For the input removals, I took the compass-frame policy from training 1 and evaluated it without retraining on an earlier stepped test of 472 starts on four held-out yards, at distances from 2 m to the full yard distance.

![Inputs removed at test time: landings and approaches on the stepped test](media/fig_input_removal.png)

*I switched off one input at a time for the stepped test of 472 starts on 4 earlier held-out yards. Panel (a) shows landings, and panel (b) shows flights that came within 1.5 m of the landing point. Open markers show the policy with all inputs.*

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

When I replaced the concept predictions with their training mean, the student still approached the door, although it rarely completed the landing. Contacts were frequent on the earlier new-yard test, where 236, 223 and 213 of 400 compass flights touched something, as did 307, 270 and 333 of 400 drone-relative flights.

## 6. Line-of-sight yaw labels

Since the expert's original yaw label can point through walls, I tested whether a label that depends on line of sight would change how the student searches. During cruise I point the new label along the expert route at a position 3 m ahead until at least 2 of 9 points on the door have a clear ray from the drone's position through the occupancy grid for 5 frames, regardless of heading. After that the label points toward the door, while approach and descent keep the original labels. This changes the yaw target on 49% of frames and keeps the routes, states, images and all other labels fixed.

I set the criteria before comparing the drone-relative recipes on the same 400 earlier-test starts. I looked for blind pointing to fall by at least 10 percentage points, along with at least 13 more flights out of 400 seeing the door or a median time to first sighting at least 20% earlier. I also required at least 13 more arrivals, which I examine by start class, and planned to use two trainings before drawing a conclusion.

In the first training on the line-of-sight labels, blind pointing fell from 0.39 to 0.22, but the student saw the door on 170 of 400 flights compared with 248 of 400 for the corresponding original-label training. It arrived on 28 of 400 compared with 50 of 400, with 20 gains and 42 losses on the paired starts (p = 0.007), and its arrival count was below the range of 33 to 57 across the three original-label trainings.

Among the 370 starts where the door was not visible in the first camera frame (outside the frame or blocked), the student scanned 6.3 of 12 heading bins before it first saw the door, compared with 5.1–5.6 bins across the original-label trainings. Blind pointing on those starts fell to 0.22 from 0.37–0.42, and the student saw the door on 140 starts compared with 197–218. I have yet to establish why it sees the door less often.

## 7. Limits and planned work

So far I have flown only in simulation, using one generator family of yards and a small set of reconstructed real scenes. On the earlier new-yard test, arrival rates were 8 to 14% for the drone-relative policy and 1 to 1.5% for the compass policy, with fewer landings and frequent contacts. In both policies the camera images are accompanied by body velocity and yaw rate.

Alongside the facing-start scoring, I plan to start the second line-of-sight training on November 30 and read it on December 1. I also plan to start a version on November 30 that masks the auxiliary head's door targets until the door is seen, with a second training on December 2.

To test an expert that searches unexplored space using only what the camera has seen, I have checked whether moving the door changes its behavior. The check is possible on 37 of the 41 yards, and on the 10 of those 37 checked so far the expert's behavior stayed the same when I moved the door. If these checks pass, the first training begins the night of December 1. For the detector-plus-search baseline, I check the off-the-shelf door detector on December 1, and if that check passes, it flies with a scripted scan on December 3.

After the RSS submission, I plan to test a fixed commit-then-descend rule on the existing policies and to extend the evaluation to 12 further yards with a third training per arm. Beyond that, I plan to test a second family of generated scenes and, if hardware is available, run the same comparison with a real quadrotor at real entrances.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`yards/`](yards/) | Blender yard and house generator, including `yardgen/`, `yardgen_v2.py`, `audit_yards.py`, and `preview_sheet.py`. |
| [`expert/`](expert/) | Privileged-state expert and goal specifications. |
| [`policy/`](policy/) | DAgger camera student and expert relabelling. |
| [`eval/`](eval/) | Door-reach and off-axis evaluation, scoring, and the launcher script. |
| [`common/`](common/) | Shared helpers: yard loading, the base expert, students, scoring and collision checks. |

## Status and dependencies

The code for the experiments added on 30 November is in [`experiments_1130/`](experiments_1130/), with a manifest ([`MANIFEST.md`](experiments_1130/MANIFEST.md)) that lists each file, what it does and which result it backs, and a log of the path substitutions made for publication ([`SANITIZE_LOG.md`](experiments_1130/SANITIZE_LOG.md)): `relabel/` (line-of-sight yaw labels, concept-mask flags, observation-aware relabelling), `teacher/` (the trainers, the observation-aware expert and its checks), `baselines/` (detect-then-search and the commit-then-descend rule), `eval/` (facing-start sets and frame sheets), `analysis/` (scoring and turning analyses) and `chain/` (the run scheduler's generator).

FLAMBE is an active research project, and the repository contains research-grade code for simulation only. Helper modules shared by the expert, policy and evaluation code are in `common/`. Nothing runs without the generated splat yards and the two external projects below.

Two external dependencies are not included in this repository: the splat simulator [FiGS-Standalone](https://github.com/madang6/FiGS-Standalone) (GPL-3.0) and [SousVide](https://github.com/StanfordMSL/SousVide) (GPL-3.0). Parts of the policy and scoring code build on SousVide's image features and data layout. Point `FLAMBE_TERRA` at the directory containing the `FiGS-Standalone` checkout. The scripts look for the checkout under `$FLAMBE_TERRA/FiGS-Standalone`.

| Variable | Path |
| --- | --- |
| `FLAMBE_ROOT` | FLAMBE repository root. |
| `FLAMBE_YARDS` | Root directory for generated yard data, defaulting to `$FLAMBE_ROOT/synth_yards`. |
| `MARBLE_ASSETS` | Asset directory used by the Blender yard generator, defaulting to `$FLAMBE_ROOT/marble_worlds/assets`. |

## License

[GPL-3.0](LICENSE). The code runs together with two GPL-3.0 projects, FiGS-Standalone and SousVide.
