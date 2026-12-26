#!/usr/bin/env python3
"""训练进度实时图 — 每局奖励 / 重置数 / alpha 三条曲线，自动刷新。

用法（在 OSP-RDW-Exact-Reproduction 目录下）：
    python plot_training_progress.py                          # 默认读 ./checkpoints/train_log.csv
    python plot_training_progress.py checkpoints_smoke/train_log.csv --refresh 10
    python plot_training_progress.py --max-episodes 400       # 显示到计划总集数

双击 plot_training.bat 可打开默认窗口。窗口打开期间每 --refresh 秒刷新一次，
训练中随时可开；关闭窗口即退出。
"""

import argparse
import csv
import os
import sys
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------
# Palette (per the dataviz reference palette, light mode)
# ------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"    # raw line
ORANGE = "#eb6834"  # rolling mean
RAW_ALPHA = 0.28

# Chinese-capable font on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10


def read_csv(path):
    """Return (episodes, steps, rewards, resets, alphas, phases, elapsed)."""
    episodes, steps, rewards, resets, alphas, phases, elapsed = (
        [], [], [], [], [], [], [])
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("episode"):
                continue
            episodes.append(int(row["episode"]))
            steps.append(int(row["total_steps"]))
            rewards.append(float(row["reward"]))
            resets.append(int(row["resets"]))
            alphas.append(float(row["alpha"]))
            phases.append(int(row["phase"]))
            elapsed.append(float(row["elapsed_sec"]))
    return (np.array(episodes), np.array(steps), np.array(rewards),
            np.array(resets), np.array(alphas), np.array(phases),
            np.array(elapsed))


def rolling_mean(x, w):
    w = max(1, min(w, len(x)))
    if len(x) == 0:
        return x
    return np.concatenate([np.full(w - 1, np.nan),
                           np.convolve(x, np.ones(w) / w, mode="valid")])


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, length=3)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(MUTED)


def main():
    parser = argparse.ArgumentParser(description="训练进度实时图")
    parser.add_argument("csv_path", nargs="?", default="checkpoints/train_log.csv",
                        help="train_log.csv 路径")
    parser.add_argument("--refresh", type=int, default=30,
                        help="刷新间隔（秒）")
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="计划总集数（横轴上限，用于看进度）")
    parser.add_argument("--smooth", type=int, default=10,
                        help="滑动平均窗口（集数）")
    parser.add_argument("--save", type=str, default=None,
                        help="渲染一次保存为 PNG 后退出（租卡等无窗口环境用）")
    args = parser.parse_args()

    fig, (ax_r, ax_s, ax_a) = plt.subplots(
        3, 1, figsize=(9, 8), sharex=True,
        facecolor=SURFACE, gridspec_kw={"hspace": 0.42},
    )
    for ax in (ax_r, ax_s, ax_a):
        style_axes(ax)

    print(f"监控 {args.csv_path}（每 {args.refresh} 秒刷新，关闭窗口退出）")

    while True:
        if not os.path.exists(args.csv_path):
            fig.suptitle("等待训练日志文件生成…", color=INK, fontsize=13)
            for ax in (ax_r, ax_s, ax_a):
                ax.clear()
                style_axes(ax)
                ax.set_visible(False)
        else:
            ep, steps, rew, res, alp, pha, ela = read_csv(args.csv_path)
            for ax in (ax_r, ax_s, ax_a):
                ax.clear()
                style_axes(ax)
                ax.set_visible(True)

            if len(ep) > 0:
                # Phase-change markers (dashed vertical lines)
                ph_changes = [0] + [i for i in range(1, len(ep))
                                    if pha[i] != pha[i - 1]]
                for i in ph_changes:
                    if i > 0:
                        for ax in (ax_r, ax_s, ax_a):
                            ax.axvline(ep[i], color=MUTED, linewidth=0.8,
                                       linestyle=(0, (4, 4)))
                        ax_r.text(ep[i], ax_r.get_ylim()[1], f"阶段{pha[i]}",
                                  color=MUTED, fontsize=8, ha="left", va="top")

                # Reward
                ax_r.plot(ep, rew, color=BLUE, linewidth=2, alpha=RAW_ALPHA)
                ax_r.plot(ep, rolling_mean(rew, args.smooth), color=BLUE,
                          linewidth=2, label=f"滑动平均({args.smooth})")
                ax_r.set_ylabel("每局奖励", color=INK)
                ax_r.legend(loc="lower right", frameon=False,
                            labelcolor=INK, fontsize=9)

                # Resets
                ax_s.plot(ep, res, color=BLUE, linewidth=2, alpha=RAW_ALPHA)
                ax_s.plot(ep, rolling_mean(res, args.smooth), color=ORANGE,
                          linewidth=2, label=f"滑动平均({args.smooth})")
                ax_s.set_ylabel("每局重置数", color=INK)
                ax_s.legend(loc="upper right", frameon=False,
                            labelcolor=INK, fontsize=9)

                # Alpha
                ax_a.plot(ep, alp, color=BLUE, linewidth=2)
                ax_a.set_ylabel("α（探索度）", color=INK)
                ax_a.set_xlabel("集数 (episode)", color=INK)

                if args.max_episodes:
                    xmax = args.max_episodes
                else:
                    xmax = max(ep[-1] * 1.05, 10)
                ax_a.set_xlim(0, xmax)

                hrs = ela[-1] / 3600.0
                fig.suptitle(
                    f"OSP 训练进度 — 第 {ep[-1]} 局 | 总步数 {steps[-1]:,} | "
                    f"已用时 {hrs:.1f} 小时"
                    + (f" | 计划 {args.max_episodes} 局"
                       if args.max_episodes else ""),
                    color=INK, fontsize=13,
                )

        try:
            fig.canvas.draw()
            fig.canvas.flush_events()
        except Exception:
            print("窗口已关闭，退出监控。")
            sys.exit(0)
        if args.save:
            fig.savefig(args.save, dpi=150, facecolor=SURFACE)
            print(f"已保存: {args.save}")
            sys.exit(0)
        time.sleep(args.refresh)


if __name__ == "__main__":
    main()
