"""Plot mean training reward per iteration for the runs in the README (small multiples, each with its own axis).
Rewards are Isaac Lab per-task reward sums, so they are NOT comparable across tasks.
usage: python scripts/plot_training_curves.py --logs <IsaacLab>/logs/rsl_rl --spot-log r_spot_flat_train.log --out docs/training_curves.png"""
import argparse, glob, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

p = argparse.ArgumentParser()
p.add_argument("--logs", required=True); p.add_argument("--spot-log"); p.add_argument("--out", default="docs/training_curves.png")
a = p.parse_args()
RUNS = [("G1 flat", "g1_flat/2026-12-17_02-24-44"), ("Cassie flat", "cassie_flat/2026-12-17_21-16-04"),
        ("Go2 rough", "unitree_go2_rough/2026-12-17_21-35-55"), ("UR10 reach", "reach_ur10/2026-12-17_23-48-12"),
        ("Franka lift cube", "franka_lift/2026-12-17_23-53-18"), ("Franka open drawer", "franka_open_drawer/2026-12-18_00-03-22")]
def tb(d):
    ea = EventAccumulator(glob.glob(f"{a.logs}/{d}/events*")[0], size_guidance={"scalars": 0}); ea.Reload()
    s = ea.Scalars("Train/mean_reward"); return np.array([x.step for x in s]), np.array([x.value for x in s])
def spot_from_text(path):
    txt = re.sub(r"\x1b\[[0-9;]*m", "", open(path, errors="ignore").read()); it = None; xs, ys = [], []
    for line in txt.splitlines():
        m = re.search(r"Learning iteration (\d+)/\d+", line)
        if m: it = int(m.group(1))
        m = re.search(r"Mean reward:\s*(-?[\d.]+)", line)
        if m and it is not None: xs.append(it); ys.append(float(m.group(1))); it = None
    return np.array(xs), np.array(ys)
series = [(n, *tb(d)) for n, d in RUNS]
if a.spot_log: series.insert(2, ("Spot flat (resumed leg, iterations 150-500)",) + spot_from_text(a.spot_log))
fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), dpi=130); axs = axs.ravel()
for ax, (n, x, y) in zip(axs, series):
    k = max(1, len(y) // 40); ys = np.convolve(y, np.ones(k) / k, mode="valid") if k > 1 else y; xs = x[k - 1:] if k > 1 else x
    ax.plot(x, y, color="#9bb7dc", lw=0.8); ax.plot(xs, ys, color="#1f4e8c", lw=1.6)
    ax.set_title(f"{n}\nlast {y[-1]:.1f} at iteration {int(x[-1])}", fontsize=8)
    if n.startswith("Spot"): ax.annotate("low start: the reward averages\nfinished episodes only", xy=(155, 20), xytext=(215, 40), fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.6)); ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False); ax.set_xlabel("iteration", fontsize=7)
for ax in axs[len(series):]: ax.axis("off")
fig.suptitle("Mean training reward per iteration (one seed each; each panel has its own scale, rewards are not comparable across tasks)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(a.out); print("wrote", a.out)
