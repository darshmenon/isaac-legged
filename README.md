# isaac-legged

### Quadruped and biped robots trained in Isaac Lab 2.1 · ANYmal-D, Go2, Spot, H1, G1, Cassie · one laptop

PPO walking policies from Isaac Lab's stock velocity tasks, trained with rsl_rl, with the training numbers and their limits. Split out of [isaac-sim-robots](https://github.com/darshmenon/isaac-sim-robots), which keeps the full history and setup notes.

<p align="center"><img src="docs/go2_rough_walk.gif" alt="Unitree Go2 walking on rough terrain in Isaac Lab" width="48%"/> <img src="docs/h1_flat_walk.gif" alt="Unitree H1 walking on flat ground" width="48%"/></p>

<details>
<summary><b>Contents</b></summary>

- [1. Status](#1-status)
- [2. Install](#2-install)
- [3. Train and record](#3-train-and-record)
- [4. Results, read honestly](#4-results-read-honestly)
- [5. Limits and not done yet](#5-limits-and-not-done-yet)
- [6. Related repos](#6-related-repos)

</details>

---

## 1. Status

| Part | State |
|---|---|
| Flat-ground walking: ANYmal-D, Go2, Spot, H1, G1, Cassie | Trained and recorded. Training-log numbers only, one seed. |
| Go2 on rough terrain | Trained twice, not converged. |
| Go2 stairs | Training finished; its result has not been opened here. |
| OP3 | Not possible on this install (needs Isaac Sim 5.x). |

## 2. Install

Works on Ubuntu 22.04 with an NVIDIA GPU and a recent driver.

```bash
python3 -m venv env && . env/bin/activate
pip install "isaacsim[all,extscache]==4.5.0" --extra-index-url https://pypi.nvidia.com
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118   # Isaac Lab 2.1 wants torch 2.5.1
pip install "setuptools<70" wheel toml "numpy==1.26.4"; pip install --no-build-isolation flatdict==4.0.1
git clone --branch v2.1.0 https://github.com/isaac-sim/IsaacLab.git && ./IsaacLab/isaaclab.sh --install rsl_rl
```

One Isaac job needs about 7 GB of RAM, and the first camera run compiles shaders for several minutes. Run jobs one at a time, capped:
`systemd-run --user -p MemoryMax=6500M -p RuntimeMaxSec=3600 <command>`

## 3. Train and record

From the `IsaacLab/` clone, one robot at a time:

```bash
scripts/train_play_record.sh go2_flat Isaac-Velocity-Flat-Unitree-Go2-v0 Isaac-Velocity-Flat-Unitree-Go2-Play-v0 2048 300
```

`scripts/train_play_record.sh` trains, then plays the checkpoint and writes an MP4 and GIF. `scripts/play_close.py` is a copy of Isaac Lab's play script with a close camera, set through environment variables (`VIEW_EYE`, `VIEW_LOOK`, `VIEW_ORIGIN`, `VIEW_RES`, and others). `scripts/play_eval.py` and `scripts/eval_policy.py` read metrics from a trained policy, and `scripts/train_stairs.py` trains the Go2 on stairs. Copy the Isaac Lab scripts into `IsaacLab/scripts/reinforcement_learning/rsl_rl/`; they keep Isaac Lab's BSD-3-Clause header.

## 4. Results, read honestly

### 4.1 Trained locomotion

PPO, Isaac Lab's stock `Isaac-Velocity-Flat-*` tasks, rsl_rl, 2048 envs, flat ground, seed 1. Numbers are the last training iteration, read from the logs.

| Robot | Iterations (wall time) | Mean reward | Velocity error xy (m/s) | Yaw error (rad/s) | Falls at the end (`base_contact` terminations per reset step; a log value, not a fall rate) |
|---|---|---|---|---|---|
| ANYmal-D | 250 (6 min 40 s) | 11.7 | 0.53 | 0.32 | 0.375, the highest of all runs |
| Unitree Go2 | 300 (4 min) | 29.0 | 0.28 | 0.45 | none |
| Unitree H1 | 400 (19 min) | 29.4 | 0.20 | 0.47 | none |
| Spot | 500 (resumed from 150 after a reboot) | 229.8 | **1.28** | 0.21 | not logged; mean episode 886 of 1000 steps, so some falls |
| Unitree G1 | 1500 (54 min) | 25.9 | 0.26 | 0.53 | none (full 1000-step episodes) |
| Cassie | 400 (16 min) | 27.0 | 0.35 | **1.04** | 0.125 (mean episode 918 of 1000 steps, so some episodes end early) |
| Go2 rough terrain (1024 envs) | 400 | 9.8 | **1.33** | 0.55 | none at the end; average terrain level only 0.27 |
| Go2 rough terrain, resumed from iteration 399 (1024 envs) | 1177 (stopped by a 90 min cap) | 12.1 | **1.09** | 0.58 | 0.33 at the last logged iteration (single value, noisy); average terrain level 2.27; mean episode 875 of 1000 steps |

<p align="center"><img src="docs/tracking_errors.png" alt="Command tracking errors per robot" width="640"></p>

### 4.2 How to read it

Without fooling yourself:
- **Rewards cannot be compared between robots.** Each task has its own reward terms and scales. Spot's 230 does not mean it walks better than Go2's 29.
- **Spot is still the weakest result.** The second run (500 iterations, up from 300) cut the velocity error from 1.79 to 1.28 m/s, which is still poor, and episodes now end early on average (886 of 1000 steps). It needs more iterations or tuning.
- **ANYmal-D was stopped early.** At 250 iterations it had the most `base_contact` terminations of all runs (0.375 per reset step; a log count, not a per-episode fall rate). Go2 and H1 logged none, but their yaw tracking (about 0.45 rad/s) is poor.
- **No evaluation was run.** These are training-log statistics, not a held-out test. One seed each, no confidence intervals, no baseline.
- **Flat ground only.** No slopes, stairs or pushes beyond the task defaults, and nothing is transferred to a real robot.

## 5. Limits and not done yet

- **Cassie:** the first run hit the 25-minute cap at iteration 248 and was recorded from iteration 200. It was re-run for the full 400 iterations once the GPU was free. Forward speed tracking is fair (0.35 m/s) but yaw tracking is poor (1.04 rad/s) and some episodes end early (mean episode 918 of 1000 steps).
- **Go2 on rough terrain, second run:** resumed from iteration 399 and stopped at 1177 by a time cap, so it is not converged. Velocity error fell from 1.33 to 1.09 m/s (still poor) and the terrain level rose from 0.27 to 2.27, but the last iteration logged some `base_contact` terminations and the figures come from one iteration of one seed. No held-out evaluation.
- **Go2 on rough terrain:** the first run was cut short and a GPU fault (NVIDIA Xid, reboot needed) killed the next attempt, so this is the third run. It completed 400 iterations: mean reward 9.8, velocity error xy 1.33 m/s (poor), average terrain level only 0.27, 1024 environments. The clip follows one of 8 robots on random rough ground. It stands and moves, but tracking is weak, and other robots in the same run sprawled flat or stayed on stairs, so this is the best of four I looked at, not typical.
- **G1:** the full run finished and it stays up, but yaw tracking is poor (0.53 rad/s) and the reward is not comparable to other robots.
- **OP3 in Isaac:** not possible on this install. The [OP3 repo](https://github.com/darshmenon/op3-bipedal-rl) needs Isaac Sim 5.x / Isaac Lab 2.3.

## 6. Related repos

- [isaacsim-quadruped-terrain](https://github.com/darshmenon/isaacsim-quadruped-terrain): PPO ANYmal C with variable impedance control across 6 terrains.
- [quadruped-robotics-stack](https://github.com/darshmenon/quadruped-robotics-stack): the Go2 stack in MuJoCo and Gazebo.
- [rl-bipedal-walking](https://github.com/darshmenon/rl-bipedal-walking), [op3-bipedal-rl](https://github.com/darshmenon/op3-bipedal-rl): humanoid walking.
- [isaac-sim-robots](https://github.com/darshmenon/isaac-sim-robots), [isaac-arms](https://github.com/darshmenon/isaac-arms), [isaac-navigation](https://github.com/darshmenon/isaac-navigation).

Code is MIT licensed (`LICENSE`); the Isaac Lab scripts keep Isaac Lab's BSD-3-Clause header. Robot models load from NVIDIA's asset server under NVIDIA's own asset licence and are not copied here.
