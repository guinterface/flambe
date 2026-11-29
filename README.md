# FLAMBE

My goal with FLAMBE is to have a drone reach the front door of a house it has never seen, using only a forward-facing camera and no GPS. The work is in simulation, in yards reconstructed as 3D Gaussian splats. Underneath it is one question: what makes a learned policy work in yards it never trained on, and why.

## Pipeline

I generate the yards procedurally in Blender. Each yard has its own house, lot and materials. I render each yard and reconstruct it as a 3D Gaussian splat. An expert with access to privileged state flies each yard.

![The privileged-state expert flying through a simulated yard](media/expert.gif)

![Pipeline: procedural yards, Gaussian-splat reconstruction, privileged expert, camera student trained by imitation, closed-loop test on unseen yards](media/fig_system.png)

I train the camera policy by imitation using DAgger. The expert relabels the states that the student itself visits during training. The student sees the camera and onboard motion only: body velocity and yaw change, with no position and no door coordinate. I evaluate it closed-loop, from fixed sets of starting positions, in yards it never trained on.

## Results so far (simulation, preliminary)

So far this comes to about 28,500 distinct scored closed-loop flights by 19 final trained policies and a few intermediate checkpoints, on 66 generated yards and 10 turned copies (43 of them used for testing). All counts below come from closed-loop flights, recounted from the stored flight files by an independent scoring step. Every landing counted was checked on its rendered frames.

**1. Changing the command frame changes generalization.** Training is identical except for one thing: the frame of the velocity command. It is either compass coordinates or the drone's own frame. On 8 newly generated yards (50 starts each, the same starts for every model), the policy reaches the door:

| command frame | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| compass (world frame) | 4 / 400 | 6 / 400 | 4 / 400 |
| drone-relative | 50 / 400 | 33 / 400 | 57 / 400 |

The gain is +42 arrivals per training on average (Welch p = 0.027) and holds on 7 of the 8 yards. Landings at the door: 0, 0, 0 against 12, 10, 20 of 400.

![Arrivals at the door on 8 new yards, per training (left) and per yard (right)](media/fig_newyards.png)

The same 50 starts on one new yard, every flight drawn from above. Green tracks reach the door before any contact.

![All 50 flights on new yard syn_208, drone-relative against compass frame](media/overhead_syn_208_body_vs_lh.png)

One start on that yard, flown by each policy (tracks drawn from above; obstacles drawn at flight height, 1.0 to 2.5 m):

| drone-relative | compass frame |
|---|---|
| ![drone-relative policy reaches the door](media/body_syn_208_g170.gif) | ![compass-frame policy from the same start](media/lh_syn_208_g170.gif) |

**2. The gain comes on starts where the camera cannot see the door.** This split was counted on 6 of the new yards (syn_201 to syn_206, 300 starts) for seeds 0 and 1. On 240 of those 300 starts no point of the door is in the image at the start. On those starts, paired by start, the drone-relative policy wins 32 to 4 (seed 0, p = 2e-6) and 18 to 5 (seed 1, p = 0.011).

![Arrivals on starts with and without the door in the first image, 6 new yards, 300 starts, seeds 0 and 1](media/fig_hidden_starts.png)

**3. "Out of view" mostly means the line of sight is blocked.** Along the expert's own 5.4 million flight steps, the door is out of view 55.7% of the time. On 43.1% of steps something blocks the line of sight to the door, on 7.8% it is above or below the frame, and on only 4.7% it is behind or beside the drone. 94.9% of starts begin with the door out of view. The expert's yaw command also turns the camera toward the door even through a wall, so the demonstrations show a bearing that the camera cannot see.

![Where the door is along the expert's demonstration steps](media/fig_door_visibility.png)

![Top view of one start. (a) The expert's yaw label points at the door through the house. (b) A sightline-aware label looks along the route until the door can be seen.](media/fig_sightline.png)

**4. Doing well on training yards does not predict generalization.** On the yards it trained on (16 yards, 800 held-out starts), the compass policy is better: 415 and 260 arrivals against 190 and 79 for the drone-relative policy (seeds 0 and 1). On new yards the order reverses. The gap between seen and unseen yards is large. Take 650 starts on 13 yards. A compass policy trained on those yards reaches the door on 313 of them. The same recipe trained on 10 other yards reaches it on 15 (paired 303 to 5, ahead on 13 of 13 yards). The second policy also trained on fewer yards, so this does not separate seeing the yard from the size of the training set.

**5. What did not work.** A teacher designed to be easier for the student to follow made copying worse on trained yards (248 against 415 of 800 arrivals). Contacts with the house remain frequent: on the new yards, 236, 223 and 213 of 400 flights touch something for the compass policy, and 307, 270 and 333 for the drone-relative one.

## What we are testing now

- **Why the frame matters.** A protocol, fixed before the results, crosses the command frame with heading access (none, or the true heading given in the state) and with the door's bearing. Door bearings come from the new yards and from turned copies of training-family yards that put the door at bearings no training door has. The decision rules are written before the data. A first read for one training per policy (seed 0, recounted): on the three turned copies whose door faces a bearing no training door has (359 starts), the compass policy reaches the door 0 times and the drone-relative policy 57 times. On the other six turned copies plus the unturned original it is 4 (all on the unturned original) against 133 of 833.

| drone-relative, turned copy | compass frame, same start |
|---|---|
| ![drone-relative policy on a turned copy of a training-family yard](media/rot_body_syn_001_rot180_v2s0_003.gif) | ![compass-frame policy from the same start](media/rot_lh_syn_001_rot180_v2s0_003.gif) |

- **Is it perception or a prior?** The trained policy is flown with one frozen image. A second policy is trained and tested with no image at all.
- **Sightline-aware demonstrations.** The expert's yaw label follows the line of sight instead of pointing through walls. These labels are built and checked; training starts next.

## Limits

Simulation only, no hardware flights yet. Arrival rates on new yards are low (8 to 14%). Results are from one generator family of yards. Both policies use body velocity and yaw change, so they are camera plus onboard motion, not camera alone.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`yards/`](yards/) | Blender yard and house generator, including `yardgen/`, `yardgen_v2.py`, `audit_yards.py`, and `preview_sheet.py`. |
| [`expert/`](expert/) | Privileged-state expert and goal specifications. |
| [`policy/`](policy/) | DAgger camera student and expert relabelling. |
| [`eval/`](eval/) | Door-reach and off-axis evaluation, scoring, and the launcher script. |
| [`common/`](common/) | Shared helpers: yard loading, the base expert, students, scoring and collision checks. |

## Status and dependencies

FLAMBE is an active research project, and the repository contains research-grade code for simulation only. Helper modules shared by the expert, policy and evaluation code are in `common/`. Nothing runs without the generated splat yards and the two external projects below.

Two external dependencies are not included in this repository: the splat simulator [FiGS-Standalone](https://github.com/madang6/FiGS-Standalone) (GPL-3.0) and [SousVide](https://github.com/StanfordMSL/SousVide) (GPL-3.0). Parts of the policy and scoring code build on SousVide's image features and data layout. Point `FLAMBE_TERRA` at the directory containing the `FiGS-Standalone` checkout. The scripts look for the checkout under `$FLAMBE_TERRA/FiGS-Standalone`.

| Variable | Path |
| --- | --- |
| `FLAMBE_ROOT` | FLAMBE repository root. |
| `FLAMBE_YARDS` | Root directory for generated yard data, defaulting to `$FLAMBE_ROOT/synth_yards`. |
| `MARBLE_ASSETS` | Asset directory used by the Blender yard generator, defaulting to `$FLAMBE_ROOT/marble_worlds/assets`. |

## License

[GPL-3.0](LICENSE). The code runs together with two GPL-3.0 projects, FiGS-Standalone and SousVide.
