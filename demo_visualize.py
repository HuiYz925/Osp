#!/usr/bin/env python3
"""
OSP 实时可视化演示
===================
展示 Voronoi 动态分区、Shutter 红线和 2 用户实时行走的动画。

论文：Jeon et al. 2022, ACM TOG (SIGGRAPH 2022)

轨迹生成：使用论文 3.4 节 / Azmandian 2016 定义的 large exploration 模式。
         S2C 控制器以用户当前位置为起点，在 5~15m 范围内随机生成目标点，
         用户到达后立即生成下一个目标。用户虚拟行走路径由这些连续目标点构成。

单步速度：每帧 ≈0.33s 真实时间 (3 仿真步/帧 × 1/90 s/步)，
         用户步行速度 1.0m/s (论文 3.4 节)，与论文一致。

用法:
    python demo_visualize.py                      # 默认: 2用户, 20x20m
    python demo_visualize.py --num-users 3        # 3用户
    python demo_visualize.py --room-size 10       # 小房间
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Point, LineString, Polygon

from config.constants import (
    MEDIUM_ROOM_SIZE,
    SIM_FPS,
    USER_WALK_SPEED,
)
from envs.physical_space import PhysicalSpace
from envs.virtual_space import VirtualSpace
from envs.user_kinematics import UserAgent, _unit
from envs.reset_executor import R2CResetExecutor
from envs.rd_controllers.s2c import S2CController
from partitioning.voronoi_partitioner import VoronoiPartitioner

# 用户配色
USER_COLORS = [
    "#e74c3c", "#3498db", "#2ecc71", "#f39c12",
    "#9b59b6", "#1abc9c", "#e67e22", "#2980b9",
]

SHUTTER_COLOR = "#c0392b"
BOUNDARY_COLOR = "#2c3e50"

_state = {}

# ---- 修复 1：重置后将用户推离边界的安全距离 ----
SAFE_PUSH_DIST = 1.5   # 米，重置完成后向内部移动的距离


def _push_away_from_boundary(user, phy, subspace_centroid):
    """
    重置后将用户物理位置向子空间内部推 SAFE_PUSH_DIST 米，
    避免刚转完朝向又撞到同一个边界 → 无限重置死循环。

    推动方向 = 向 centroid 的方向（即用户内部方向）。
    """
    current_pos = user.phy_pos.copy()
    to_center = np.array(subspace_centroid, dtype=float) - current_pos
    direction = _unit(to_center)

    # 沿内部方向推 SAFE_PUSH_DIST 米
    new_pos = current_pos + direction * SAFE_PUSH_DIST

    # 确保新位置仍在 walkable area 内
    new_pt = Point(float(new_pos[0]), float(new_pos[1]))
    if phy.walkable_area.contains(new_pt):
        user.phy_pos = new_pos
    else:
        # 如果 centroid 方向不可行，尝试多个方向
        for angle in np.linspace(0, 2 * np.pi, 8):
            d = np.array([np.cos(angle), np.sin(angle)])
            candidate = current_pos + d * SAFE_PUSH_DIST
            pt = Point(float(candidate[0]), float(candidate[1]))
            if phy.walkable_area.contains(pt):
                user.phy_pos = candidate
                break


def build_scene(num_users: int, room_size: float):
    """初始化场景、用户（均匀散布起始位置）、分区器。"""
    rng = np.random.RandomState(42)

    phy = PhysicalSpace(width=room_size, height=room_size)
    vir = VirtualSpace(width=100.0, height=100.0)
    partitioner = VoronoiPartitioner()
    controller = S2CController()
    resetter = R2CResetExecutor()

    # ---- 用户起始位置均匀分布（不在边界附近） ----
    margin = max(2.0, room_size * 0.1)
    cx, cy = room_size / 2.0, room_size / 2.0
    radius = room_size * 0.25

    users = {}
    for i in range(num_users):
        name = f"User_{i}"
        angle = 2.0 * np.pi * i / num_users
        ix = cx + np.cos(angle) * radius
        iy = cy + np.sin(angle) * radius
        # 确保在边界内
        ix = np.clip(ix, margin, room_size - margin)
        iy = np.clip(iy, margin, room_size - margin)

        ph = rng.uniform(0, 2 * np.pi)
        vp = vir.random_interior_point(rng)
        vh = rng.uniform(0, 2 * np.pi)

        u = UserAgent(
            name=name,
            init_phy_pos=(float(ix), float(iy)),
            init_phy_heading=ph,
            init_vir_pos=(vp.x, vp.y),
            init_vir_heading=vh,
        )
        u.reset()
        u.current_target = vir.generate_next_target(
            u.vir_point, (1.0, 0.0), mode="large_exploration", rng=rng,
        )
        users[name] = u

    # 初始 Voronoi 分区
    seeds = np.array([[u.phy_pos[0], u.phy_pos[1]] for u in users.values()])
    subspaces, shutters, centroids = partitioner.partition(
        phy.walkable_area, num_users, seed_points=seeds,
    )
    for edge in shutters:
        shutter_body = edge.buffer(0.25, cap_style="flat")
        phy._shutters.append((edge, shutter_body))

    _state["phy"] = phy
    _state["vir"] = vir
    _state["users"] = users
    _state["partitioner"] = partitioner
    _state["controller"] = controller
    _state["resetter"] = resetter
    _state["subspaces"] = subspaces
    _state["shutters"] = shutters
    _state["centroids"] = centroids
    _state["rng"] = rng
    _state["frame"] = 0
    _state["num_users"] = num_users
    _state["trails"] = {name: [] for name in users}
    _state["recent_resets"] = {name: 0 for name in users}  # 防重复触发


def step_simulation():
    """推进 1 个仿真步（1/90 秒）。每个动画帧调用 3 次以匹配真实时间。"""
    phy = _state["phy"]
    vir = _state["vir"]
    users = _state["users"]
    partitioner = _state["partitioner"]
    controller = _state["controller"]
    resetter = _state["resetter"]
    rng = _state["rng"]
    subspaces = _state["subspaces"]
    shutters = _state["shutters"]
    centroids = _state["centroids"]
    num_users = _state["num_users"]

    user_list = list(users.values())
    room = phy.walkable_area

    # 每 30 仿真步重新 Voronoi 分区
    if _state["frame"] % 30 == 0:
        seeds = np.array([[u.phy_pos[0], u.phy_pos[1]] for u in user_list])
        subspaces, shutters, centroids = partitioner.partition(
            room, num_users, seed_points=seeds,
        )
        phy._shutters = []
        for edge in shutters:
            shutter_body = edge.buffer(0.25, cap_style="flat")
            phy._shutters.append((edge, shutter_body))
        _state["subspaces"] = subspaces
        _state["shutters"] = shutters
        _state["centroids"] = centroids

    for i, user in enumerate(user_list):
        sub = subspaces[i] if i < len(subspaces) else room
        cent = centroids[i] if i < len(centroids) else np.array([room.centroid.x, room.centroid.y])

        shutter_edges = [s for s in shutters]
        controller.apply(user, sub, cent, shutter_edges=shutter_edges)
        user.step()

        # ---- 重置防抖：刚结束重置 30 帧内不触发新重置 ----
        if _state["recent_resets"].get(user.name, 0) > 0:
            _state["recent_resets"][user.name] -= 1

        # ---- 碰撞检测 + 防抖 ----
        if not user.is_resetting and _state["recent_resets"].get(user.name, 0) <= 0:
            bc = phy.check_boundary_collision(user.phy_point)
            sc = phy.check_shutter_collision(user.phy_point)
            if bc:
                resetter.trigger(user, cent, "boundary")
                _state["recent_resets"][user.name] = 30  # 30 帧 ≈ 0.33s 冷却
                # 修复 1：立即将用户推离边界
                _push_away_from_boundary(user, phy, cent)
            elif sc:
                resetter.trigger(user, cent, "shutter")
                _state["recent_resets"][user.name] = 30

        # ---- 每次非重置帧检查是否离边界太近，太近就推一把 ----
        if not user.is_resetting:
            d = phy.distance_to_boundary(user.phy_point)
            if d < 0.5:  # USER_RADIUS
                _push_away_from_boundary(user, phy, cent)

        # ---- 虚拟目标到达检测 ----
        if user.current_target is not None:
            if vir.is_target_reached(user.vir_point, user.current_target):
                user.targets_collected += 1
                user.current_target = vir.generate_next_target(
                    user.vir_point, tuple(user.vir_fwd),
                    mode="large_exploration", rng=rng,
                )

        # 记录轨迹（最多保留 1000 点）
        _state["trails"][user.name].append((float(user.phy_pos[0]), float(user.phy_pos[1])))
        if len(_state["trails"][user.name]) > 1000:
            _state["trails"][user.name] = _state["trails"][user.name][-1000:]

    _state["frame"] += 1


def draw_frame(ax):
    """绘制当前帧——领域、快门、用户、轨迹。"""
    ax.clear()

    phy = _state["phy"]
    users = _state["users"]
    subspaces = _state["subspaces"]
    shutters = _state["shutters"]
    num_users = _state["num_users"]
    w, h = phy.width, phy.height

    # 物理空间边界
    ax.add_patch(plt.Rectangle((0, 0), w, h, fill=False,
                                edgecolor=BOUNDARY_COLOR, linewidth=3, zorder=1))

    # 子空间领域填充
    for i, sp in enumerate(subspaces):
        if i >= num_users or sp.is_empty:
            continue
        color = USER_COLORS[i % len(USER_COLORS)]
        coords = list(sp.exterior.coords)
        ax.add_patch(MplPolygon(coords, facecolor=color, edgecolor="none",
                                alpha=0.10, zorder=2))

    # 快门红线
    for sh in shutters:
        if sh.is_empty:
            continue
        coords = list(sh.coords)
        ax.plot([coords[0][0], coords[1][0]], [coords[0][1], coords[1][1]],
                color=SHUTTER_COLOR, linewidth=3, alpha=0.85, zorder=3)

    # 用户轨迹
    for i, (name, trail) in enumerate(_state["trails"].items()):
        if len(trail) < 2:
            continue
        color = USER_COLORS[i % len(USER_COLORS)]
        xs = [p[0] for p in trail]
        ys = [p[1] for p in trail]
        ax.plot(xs, ys, color=color, linewidth=1.0, alpha=0.35, zorder=4)

    # 用户位置 + 朝向箭头
    user_list = list(users.values())
    for i, user in enumerate(user_list):
        color = USER_COLORS[i % len(USER_COLORS)]
        px, py = float(user.phy_pos[0]), float(user.phy_pos[1])
        fwd = user.phy_fwd
        arrow_len = 2.5
        dx = float(fwd[0]) * arrow_len
        dy = float(fwd[1]) * arrow_len

        # 身体
        ax.add_patch(plt.Circle((px, py), 0.5, facecolor=color,
                                edgecolor="white", linewidth=1.5, alpha=0.95, zorder=5))
        # 朝向
        ax.arrow(px, py, dx, dy, head_width=0.7, head_length=0.9,
                 fc=color, ec=color, linewidth=2.5, alpha=0.95, zorder=5)

        # 状态标签
        status = "RESET" if user.is_resetting else ""
        if status:
            ax.text(px + 1.2, py + 1.2, status, fontsize=8,
                    color="red", fontweight="bold", zorder=6)

        # 虚拟目标连线（虚线）
        if user.current_target is not None:
            pass  # 虚拟目标信息已在上方标题栏显示

    # 标题和信息
    frame = _state["frame"]
    total_resets = sum(u.cumulative_resets for u in user_list)
    total_boundary = sum(u.cumulative_boundary_resets for u in user_list)
    total_shutter = sum(u.cumulative_shutter_resets for u in user_list)

    ax.set_title(
        f"OSP — Dynamic Optimal Space Partitioning  |  "
        f"Frame: {frame}  |  Resets: {total_resets} (B={total_boundary} S={total_shutter})  |  "
        f"Users: {num_users}",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlim(-1.5, w + 1.5)
    ax.set_ylim(-1.5, h + 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel(f"X (m)  —  Walk speed: {USER_WALK_SPEED} m/s  |  "
                  f"Sim: {SIM_FPS} Hz  |  Partition: voronoi / 30 steps",
                  fontsize=10)
    ax.set_ylabel("Y (m)", fontsize=10)
    ax.grid(True, alpha=0.12)


def main():
    parser = argparse.ArgumentParser(
        description="OSP 实时可视化 — 论文 Jeon et al. 2022 (SIGGRAPH)"
    )
    parser.add_argument("--num-users", type=int, default=3,
                        help="用户数（默认 2，与论文一致）")
    parser.add_argument("--room-size", type=float, default=MEDIUM_ROOM_SIZE,
                        help="房间尺寸 (m)")
    parser.add_argument("--fps", type=int, default=30,
                        help="显示帧率")
    parser.add_argument("--duration", type=int, default=120,
                        help="演示时长 (秒)")
    args = parser.parse_args()

    print(f"OSP Dynamic Partition 实时可视化")
    print(f"  用户数: {args.num_users}")
    print(f"  房间:   {args.room_size}×{args.room_size} m")
    print(f"  步速:   {USER_WALK_SPEED} m/s (论文 3.4 节)")
    print(f"  轨迹:   large exploration, 5–15m 随机目标 (Azmandian 2016)")
    print(f"  控制器: S2C (Steer-to-Center)")
    print()

    build_scene(args.num_users, args.room_size)
    print("启动可视化窗口...\n")

    fig, ax = plt.subplots(figsize=(11, 11))

    total_frames = args.duration * args.fps
    # 修复 2：每动画帧推进 N 个仿真步以匹配真实时间
    sim_steps_per_frame = max(1, SIM_FPS // args.fps)  # 90/30 = 3

    def animate(frame_idx):
        for _ in range(sim_steps_per_frame):
            step_simulation()
        draw_frame(ax)

        if frame_idx % (args.fps * 5) == 0:  # 每 5 秒打印
            users = _state["users"]
            total_r = sum(u.cumulative_resets for u in users.values())
            total_b = sum(u.cumulative_boundary_resets for u in users.values())
            print(f"  [{(frame_idx / args.fps):6.1f}s]  Frame {_state['frame']:6d}  |  "
                  f"Resets: {total_r} (B={total_b})")

    ani = animation.FuncAnimation(
        fig, animate,
        frames=total_frames,
        interval=int(1000 / args.fps),
        blit=False,
        repeat=False,
    )

    plt.tight_layout()
    plt.show()

    # 结束统计
    users_list = list(_state["users"].values())
    print("\n" + "="*55)
    print("  演示结束 — 统计")
    print("="*55)
    print(f"  总帧数:         {_state['frame']}")
    print(f"  总重置次数:     {sum(u.cumulative_resets for u in users_list)}")
    for u in users_list:
        print(f"    {u.name}:    {u.cumulative_resets:4d} resets "
              f"(boundary={u.cumulative_boundary_resets}, "
              f"shutter={u.cumulative_shutter_resets})")
    print(f"  总虚拟步数:     {users_list[0].targets_collected if users_list else 0} targets")
    print("="*55)


if __name__ == "__main__":
    main()
