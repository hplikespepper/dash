import os, glob
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

LOGDIR = "results_3/dash_hivt_standard/lightning_logs"
# LOGDIR = "origin_result/lightning_logs"
TAGS = ["train_consistency_loss_epoch"]   # 需要画的标量
AGG = "mean"   # 当同一 step 有多值时： 'mean' | 'last' | 'first'
SMOOTH_WIN = 0 # >0 启用移动平均，例如 21

def moving_avg(x, k):
    if k <= 1: return x
    k = int(k)
    pad = k // 2
    xpad = np.pad(x, (pad, k-1-pad), mode="edge")
    w = np.ones(k) / k
    return np.convolve(xpad, w, mode="valid")

def load_scalars_from_dir(dir_path):
    """返回 {tag: (steps, values)}，会把目录下多个 events 文件合并。"""
    ea = event_accumulator.EventAccumulator(
        dir_path,
        size_guidance={event_accumulator.SCALARS: 0},  # 全量
    )
    ea.Reload()

    out = {}
    for tag in ea.Tags().get("scalars", []):
        if tag not in TAGS:
            continue
        evs = ea.Scalars(tag)
        # 聚合同 step
        by_step = {}
        for e in evs:
            by_step.setdefault(e.step, []).append(e.value)

        steps = np.array(sorted(by_step.keys()), dtype=np.int64)
        vals_list = [by_step[s] for s in steps]
        if AGG == "mean":
            vals = np.array([np.mean(v) for v in vals_list], dtype=np.float64)
        elif AGG == "last":
            vals = np.array([v[-1] for v in vals_list], dtype=np.float64)
        else:  # 'first'
            vals = np.array([v[0] for v in vals_list], dtype=np.float64)

        out[tag] = (steps, vals)
    return out

def main():
    # 手动改 version_x 即可
    run = os.path.join(LOGDIR, "version_0")
    scalars = load_scalars_from_dir(run)

    for tag in TAGS:
        if tag not in scalars:
            print(f"[WARN] {tag} not found in {run}")
            continue
        steps, vals = scalars[tag]
        if SMOOTH_WIN and len(vals) >= SMOOTH_WIN:
            vals = moving_avg(vals, SMOOTH_WIN)

        plt.figure(figsize=(8,5), dpi=160)
        plt.plot(steps, vals, linewidth=1.6)
        plt.xlabel("Step")  # 或换成 "Epoch"，结合你的转换逻辑
        plt.ylabel("Value")
        plt.title(tag)      # 👈 标题直接用 TAG
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(f"{tag}.png")
        plt.show()

if __name__ == "__main__":
    main()
