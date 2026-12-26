#!/usr/bin/env python3
"""可视化：空间划分到底是怎么做的（E1 真实流程的教学版）。

画面元素（从下往上）：
  背景热图   = R2MPE 预测可达区域（每人未来可能走到的位置，叠加显示）
  彩色填充   = 每个用户的领地（凸 Voronoi / 功率图单元）
  红色粗线   = 快门（shutter）。用户身体碰到它 = 一次"快门重置"
  空心方块   = 种子（seed）——领地的锚点。领地的边界由种子之间的距离决定
  白色细箭头 = 位置 → 种子的偏移量（--method seed 时由 R2MPE 墙压产生；
               室内用户偏移≈0，贴墙用户被推向室内）
  × 标记     = 领地质心（控制器的转向目标：用户被"拉"向质心）
  圆 + 箭头  = 用户身体和朝向；橙色外圈闪烁 = 刚发生重置

用法：
  python demo_visualize_partition.py                     # 默认 2 人 10m，R2MPE 种子
  python demo_visualize_partition.py --method voronoi    # 纯 Voronoi（种子=位置，无预测）
  python demo_visualize_partition.py --method seed --beta 2.0
  python demo_visualize_partition.py --controller s2c --room 20 --users 3

  # 预设轨迹 + pyrdw 虚拟场景（演示用）：
  python demo_visualize_partition.py --scripted
  python demo_visualize_partition.py --scripted --no-partition   # 对照：关闭划分会撞人
  # 概念示意：虚拟严格走 pyrdw 预计算轨迹，物理 = 压缩映射（非实验结果）
  python demo_visualize_partition.py --virt-path
关闭窗口即结束，控制台打印整段统计（T / 边界 / 快门 / 用户碰撞）。
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon as MplPolygon, Circle, Rectangle
from shapely.geometry import Point as SPoint

# Windows 中文字体（缺字体时 matplotlib 会显示方块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from config.constants import SIM_FPS, SIM_DT, USER_RADIUS
from envs.physical_space import PhysicalSpace
from envs.virtual_space import VirtualSpace
from envs.user_kinematics import UserAgent, RESET_GRACE_FRAMES, _angle_diff
from envs.reset_executor import R2CResetExecutor
from envs.rd_controllers.apf_sc import APFSCController
from envs.rd_controllers.s2c import S2CController
from partitioning.voronoi_partitioner import VoronoiPartitioner
from evaluation.r2mpe_seed_driver import R2MPESeedDriver
from prediction.r2mpe_model import R2MPEField

USER_COLORS = [
    "#e74c3c", "#2980b9", "#27ae60", "#f39c12",
    "#8e44ad", "#16a085", "#d35400", "#c0392b",
]
SHUTTER_COLOR = "#c0392b"
WALL_COLOR = "#2c3e50"
SEED_EDGE = "#111111"
RESET_FLASH_FRAMES = 60          # 重置后橙色圈闪烁多久（仿真步）
REPARTITION_EVERY = 30           # 与 E1 几何基线一致：每 30 步重划分
TRAIL_KEEP = 900

# ===== 手动轨迹（物理坐标，米）=====
# 两人从物理房间左下 / 右下出发，按路点走；设计成在房间中心/边缘多次相遇。
SCRIPTED_PATHS = {
    "user_0": [(2.0, 2.0), (8.0, 8.0), (2.0, 8.0), (8.0, 2.0), (2.0, 2.0)],
    "user_1": [(8.0, 2.0), (2.0, 8.0), (8.0, 8.0), (2.0, 2.0), (8.0, 2.0)],
}

# 默认虚拟场景：pyrdw 的 50m×50m complex 场景（够大，轨迹不会走出边界）
DEFAULT_VIRTUAL_SCENE = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "pyrdwdata", "vir", "complex5000x5000.json"))


def load_pyrdw_scene(path):
    """加载 pyrdw 场景 JSON -> (name, [(is_out_bound, Polygon), ...])，单位米。

    pyrdw 场景坐标 100 = 1 米；bounds 里 is_out_bound=True 是外边界，
    其余是障碍物轮廓。
    """
    import json
    from shapely.geometry import Polygon as SPolygon

    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    scale = 0.01
    polys = []
    for b in d.get("bounds", []):
        pts = [(float(p[0]) * scale, float(p[1]) * scale) for p in b["points"]]
        if len(pts) < 3:
            continue
        poly = SPolygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        polys.append((bool(b.get("is_out_bound", False)), poly))
    return d.get("name", os.path.basename(path)), polys


def _free_virtual_start(polys, cx, cy):
    """在场景中靠近 (cx, cy) 找一个不在障碍物内的点。"""
    from shapely.geometry import Point as SPoint

    outer = next((p for is_out, p in polys if is_out), None)
    obstacles = [p for is_out, p in polys if not is_out]
    if outer is None:
        return cx, cy
    for rr in np.linspace(0.0, 4.0, 17):
        for ang in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
            pt = SPoint(cx + rr * np.cos(ang), cy + rr * np.sin(ang))
            if outer.contains(pt) and not any(ob.contains(pt) for ob in obstacles):
                return float(pt.x), float(pt.y)
    return float(outer.centroid.x), float(outer.centroid.y)


# 虚拟路径跟随模式的默认场景（带 pyrdw 预计算轨迹库）
DEFAULT_VIRT_PATH_SCENE = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "pyrdwdata", "vir", "abnormal_s1.json"))


def load_pyrdw_traj(path, spacing=0.5):
    """加载 pyrdw 预计算虚拟轨迹 -> [(x, y), ...]（米）。

    原始轨迹点非常密集（每厘米一个点），直接跟会抖动；先按弧长重采样
    到约 spacing 米，再做窗口 5 的滑动平均，得到平滑可跟随的路径。
    """
    import json
    import math

    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    pts = [(float(p[0]) * 0.01, float(p[1]) * 0.01) for p in d["targets"]]

    out = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= spacing:
            out.append(p)
    if len(out) >= 5:
        sm = [out[0]]
        for i in range(1, len(out) - 1):
            lo, hi = max(0, i - 2), min(len(out), i + 3)
            xs = [out[j][0] for j in range(lo, hi)]
            ys = [out[j][1] for j in range(lo, hi)]
            sm.append((sum(xs) / len(xs), sum(ys) / len(ys)))
        sm.append(out[-1])
        out = sm
    return out


_state = {}


# ---------------------------------------------------------------------------
def build_scene(args):
    rng = np.random.RandomState(args.seed)

    phy = PhysicalSpace(width=args.room, height=args.room)
    vir = VirtualSpace(width=100.0, height=100.0)
    if args.controller == "apf":
        controller = APFSCController(
            prediction_lookahead=args.frdw_lookahead,
            prediction_mu=args.frdw_mu)
    else:
        controller = S2CController(
            prediction_lookahead=args.frdw_lookahead,
            prediction_mu=args.frdw_mu)
    partitioner = VoronoiPartitioner()
    reset_ex = R2CResetExecutor()

    # --- 手动轨迹（演示用，物理层脚本）---
    scripted = {}
    if args.scripted:
        for i in range(args.users):
            name = f"user_{i}"
            scripted[name] = [tuple(p) for p in SCRIPTED_PATHS.get(name, [])]

    # --- 虚拟场景（pyrdw JSON）---
    scene_name, scene_polys = None, []
    if args.virtual_scene:
        try:
            scene_name, scene_polys = load_pyrdw_scene(args.virtual_scene)
            print(f"  虚拟场景: {scene_name}（{len(scene_polys)} 个轮廓）")
        except Exception as exc:
            print(f"[警告] 虚拟场景加载失败：{exc}")

    # --- 虚拟路径跟随（pyrdw 预计算轨迹）---
    # 虚拟：严格沿预设轨迹走（只影响右侧面板）；
    # 物理：完全交给我们的方法（划分 + 预测增益 + APF-SC），
    #       两人分别从房间左下 / 右下出发。
    virt_paths, virt_idx = {}, {}
    if args.virt_path:
        scene_dir = os.path.dirname(os.path.abspath(args.virtual_scene))
        traj_dir = os.path.join(scene_dir, "simu_trajs", scene_name or "")
        for i in range(args.users):
            fname = os.path.join(traj_dir, f"tiling_rand_{i}.json")
            if not os.path.exists(fname):
                fname = os.path.join(traj_dir, "tiling_rand_0.json")
            path = load_pyrdw_traj(fname)
            nm = f"user_{i}"
            virt_paths[nm] = path
            virt_idx[nm] = 1
            print(f"  虚拟轨迹 {nm}: {os.path.basename(fname)}（{len(path)} 个路点）")

    vir_starts = []
    if scene_polys:
        outer = next((p for is_out, p in scene_polys if is_out), None)
        if outer is not None:
            minx, miny, maxx, maxy = outer.bounds
            w, h = maxx - minx, maxy - miny
            cands = [(minx + 0.30 * w, miny + 0.30 * h),
                     (minx + 0.70 * w, miny + 0.70 * h)]
            vir_starts = [_free_virtual_start(scene_polys, cx, cy)
                          for cx, cy in cands]

    users = {}
    for i in range(args.users):
        name = f"user_{i}"
        if name in virt_paths:
            # 虚拟路径跟随：虚拟起点=轨迹首点，物理起点=房间左下/右下
            vpath = virt_paths[name]
            vx, vy = vpath[0]
            vh = float(np.arctan2(vpath[1][1] - vy, vpath[1][0] - vx))
            if i % 2 == 0:
                pp = (2.0, 2.0)
            else:
                pp = (float(args.room) - 2.0, 2.0)
            ph = float(np.arctan2(args.room / 2.0 - pp[1],
                                  args.room / 2.0 - pp[0]))
        elif name in scripted and scripted[name]:
            sx, sy = scripted[name][0]
            pp = (float(sx), float(sy))
            nxt = scripted[name][1] if len(scripted[name]) > 1 else (sx + 1.0, sy)
            ph = float(np.arctan2(nxt[1] - sy, nxt[0] - sx))
            if i < len(vir_starts):
                vx, vy = vir_starts[i]
            else:
                vp = vir.random_interior_point(rng)
                vx, vy = float(vp.x), float(vp.y)
            vh = rng.uniform(0, 2 * np.pi)
        else:
            p = phy.random_interior_point(rng)
            pp = (float(p.x), float(p.y))
            ph = rng.uniform(0, 2 * np.pi)
            if i < len(vir_starts):
                vx, vy = vir_starts[i]
            else:
                vp = vir.random_interior_point(rng)
                vx, vy = float(vp.x), float(vp.y)
            vh = rng.uniform(0, 2 * np.pi)
        u = UserAgent(name, pp, ph, (vx, vy), vh)
        u.reset()
        u.current_target = vir.generate_next_target(
            u.vir_point, (1.0, 0.0), mode="large_exploration", rng=rng)
        users[name] = u

    driver = None
    if args.method == "seed":
        driver = R2MPESeedDriver(args.users, beta=args.beta, max_offset=2.0)

    room_poly = phy.walkable_area
    seeds = np.array([[u.phy_pos[0], u.phy_pos[1]] for u in users.values()])
    if driver is not None:
        driver.reset(users, phy, vir, None, None)
        offsets = driver.get_offsets(users, phy, vir, None, None)
        seeds = seeds + offsets
    else:
        offsets = np.zeros_like(seeds)

    partition_on = not args.no_partition
    if partition_on:
        subspaces, shutters, centroids = partitioner.partition(
            room_poly, args.users, seed_points=seeds)
        phy.set_shutters(shutters)
    else:
        # 对照：共享空间，无划分、无快门
        subspaces = [room_poly] * args.users
        centroids = [np.array([room_poly.centroid.x, room_poly.centroid.y])] * args.users
        shutters = []
        phy.set_shutters([])

    _state.update(dict(
        phy=phy, vir=vir, users=users, controller=controller,
        partitioner=partitioner, reset_ex=reset_ex, driver=driver,
        room_poly=room_poly, room_size=args.room, num_users=args.users,
        seeds=seeds, offsets=offsets,
        subspaces=subspaces, shutters=shutters, centroids=centroids,
        rng=rng, step=0, path_mode="large_exploration",
        trails={n: [] for n in users},
        grace={n: 0 for n in users},
        flash={n: -10**9 for n in users},
        field=R2MPEField(room_poly),
        n_cad=0,
        frdw_lookahead=args.frdw_lookahead,
        frdw_mu=args.frdw_mu,
        scripted=scripted,
        scripted_template={n: list(p) for n, p in scripted.items()},
        virt_paths=virt_paths,
        virt_idx=virt_idx,
        scene_name=scene_name,
        scene_polys=scene_polys,
        partition_on=partition_on,
        vir_trails={n: [] for n in users},
    ))


# ---------------------------------------------------------------------------
def step_simulation():
    st = _state
    phy, vir, users = st["phy"], st["vir"], st["users"]
    user_list = list(users.values())
    room = st["room_poly"]

    # --- 重划分（每 30 步）：种子 = 位置 (+ R2MPE 偏移) → Voronoi ---
    if st["partition_on"] and st["step"] % REPARTITION_EVERY == 0:
        seeds = np.array([[u.phy_pos[0], u.phy_pos[1]] for u in user_list])
        if st["driver"] is not None:
            offs = st["driver"].get_offsets(
                users, phy, vir, st["subspaces"], st["centroids"])
        else:
            offs = np.zeros_like(seeds)
        st["offsets"] = offs
        st["seeds"] = seeds + offs
        st["subspaces"], st["shutters"], st["centroids"] = \
            st["partitioner"].partition(room, st["num_users"],
                                        seed_points=st["seeds"])
        phy.set_shutters(st["shutters"])
        st["n_cad"] += 1

    for i, user in enumerate(user_list):
        sub = st["subspaces"][i] if i < len(st["subspaces"]) else room
        cent = st["centroids"][i] if i < len(st["centroids"]) else st["centroids"][0]

        # --- 手动轨迹：朝当前物理路点走；撞到快门/墙就沿边滑动 ---
        # 关键：转向按真实角速度限速（90°/s），并且同步旋转虚拟朝向，
        # 这样虚拟轨迹 = 物理轨迹的同形状副本（RDW 的正确耦合方式）。
        # 重置期间（is_resetting）不碰朝向，让重置动作正常执行。
        path = st["scripted"].get(user.name)
        if path and not user.is_resetting:
            px, py = float(user.phy_pos[0]), float(user.phy_pos[1])
            d0 = float(np.hypot(path[0][0] - px, path[0][1] - py))
            if d0 < 0.30:
                if len(path) > 1:
                    path.pop(0)          # 到达 → 换下一个路点
                else:
                    # 走完一圈：从头再来（循环演示）
                    path[:] = st["scripted_template"][user.name][:]
            else:
                desired = float(np.arctan2(path[0][1] - py, path[0][0] - px))

                def _blocked(ang):
                    # 沿该方向短射线探测（快门带宽 0.5m，多采样几个点）
                    for probe in (0.25, 0.45, 0.65):
                        p = SPoint(px + probe * np.cos(ang),
                                   py + probe * np.sin(ang))
                        if st["phy"].check_any_collision(p)[0]:
                            return True
                    return False

                heading = desired
                if _blocked(desired):
                    # 沿快门/墙的切线方向找一条可走的路（先小偏角再大偏角）
                    for dth in (0.6, -0.6, 1.2, -1.2, 1.8, -1.8,
                                2.4, -2.4, 3.0, -3.0):
                        if not _blocked(desired + dth):
                            heading = desired + dth
                            break

                # 限速转向（与 user.step() 的 90°/s 上限一致）+ 虚拟朝向同步
                max_turn = np.radians(user.turn_speed) * SIM_DT
                rot = float(np.clip(_angle_diff(user.phy_heading, heading),
                                    -max_turn, max_turn))
                user.phy_heading = (user.phy_heading + rot) % (2.0 * np.pi)
                user.vir_heading = (user.vir_heading + rot) % (2.0 * np.pi)

        st["controller"].apply(user, sub, cent,
                               shutter_edges=st["shutters"],
                               other_users=user_list)

        # --- 虚拟路径跟随：虚拟严格沿 pyrdw 预设轨迹；物理交给我们的方法 ---
        path_pos = path_heading = None
        vp = st["virt_paths"].get(user.name)
        if vp is not None:
            idx = st["virt_idx"][user.name]
            # 提前跳过近路点（1m 内），否则会在直角处绕着路点打转
            while idx < len(vp) - 1 and float(np.hypot(
                    vp[idx][0] - user.vir_pos[0],
                    vp[idx][1] - user.vir_pos[1])) < 1.0:
                idx += 1
            if idx >= len(vp) - 1:
                vp.reverse()              # 走到终点：原路返回
                idx = 1
            st["virt_idx"][user.name] = idx
            tx, ty = vp[idx]
            desired_v = float(np.arctan2(ty - user.vir_pos[1],
                                         tx - user.vir_pos[0]))
            max_turn = np.radians(user.turn_speed) * SIM_DT
            d = float(np.clip(_angle_diff(user.vir_heading, desired_v),
                              -max_turn, max_turn))
            user.vir_heading = (user.vir_heading + d) % (2.0 * np.pi)
            user.vir_pos = user.vir_pos + user.vir_fwd * (1.0 * SIM_DT)
            path_pos = user.vir_pos.copy()
            path_heading = user.vir_heading

        if path:
            # 关掉控制器的转向/增益，让脚本路径生效
            user.curvature_gain = 0.0
            user.trans_gain = 1.0
            user.rot_gain = 1.0
        # 重置期间身体原地旋转：虚拟朝向必须跟着转（演示层同步）。
        # 核心运动学里 R2C 重置只转物理朝向，这是训练用的既有行为，不动它。
        was_resetting = user.is_resetting
        h_before = user.phy_heading
        user.step()
        if was_resetting:
            d_reset = _angle_diff(h_before, user.phy_heading)
            user.vir_heading = (user.vir_heading + d_reset) % (2.0 * np.pi)
        if path_pos is not None:
            # 虚拟状态保持在预设轨迹上（物理由控制器驱动，虚拟不被增益带走）
            user.vir_pos = path_pos
            user.vir_heading = path_heading

        if st["step"] % 3 == 0:
            st["trails"][user.name].append(
                (float(user.phy_pos[0]), float(user.phy_pos[1])))
            if len(st["trails"][user.name]) > TRAIL_KEEP:
                st["trails"][user.name] = st["trails"][user.name][-TRAIL_KEEP:]
            st["vir_trails"][user.name].append(
                (float(user.vir_pos[0]), float(user.vir_pos[1])))
            if len(st["vir_trails"][user.name]) > TRAIL_KEEP:
                st["vir_trails"][user.name] = \
                    st["vir_trails"][user.name][-TRAIL_KEEP:]

        if not user.is_resetting:
            if st["grace"][user.name] > 0:
                st["grace"][user.name] -= 1
            else:
                collided, ctype = phy.check_any_collision(user.phy_point)
                if collided:
                    st["reset_ex"].trigger(user, cent, ctype)
                    st["grace"][user.name] = RESET_GRACE_FRAMES
                    st["flash"][user.name] = st["step"]

        if user.current_target is not None and \
                vir.is_target_reached(user.vir_point, user.current_target):
            user.targets_collected += 1
            user.current_target = vir.generate_next_target(
                user.vir_point, tuple(user.vir_fwd),
                mode=st["path_mode"], rng=st["rng"])

    # --- 用户-用户碰撞（划分开着时快门会先挡住，碰撞应为 0）---
    min_sep = 2.0 * USER_RADIUS
    for i in range(st["num_users"] - 1):
        ui = user_list[i]
        if ui.is_resetting or st["grace"][ui.name] > 0:
            continue
        for j in range(i + 1, st["num_users"]):
            uj = user_list[j]
            if uj.is_resetting or st["grace"][uj.name] > 0:
                continue
            if float(np.linalg.norm(ui.phy_pos - uj.phy_pos)) >= min_sep:
                continue
            k = i if ui.cumulative_resets <= uj.cumulative_resets else j
            uk = user_list[k]
            cent_k = st["centroids"][k] if k < len(st["centroids"]) else st["centroids"][0]
            st["reset_ex"].trigger(uk, cent_k, reset_type="user")
            st["grace"][uk.name] = RESET_GRACE_FRAMES

    st["step"] += 1


# ---------------------------------------------------------------------------
def _current_pressures():
    """每人的 R2MPE 墙压 P（HUD 显示用）。"""
    st = _state
    field = st["field"]
    out = []
    for user in st["users"].values():
        h = float(user.phy_heading)
        fwd = np.array([np.cos(h), np.sin(h)])
        out.append(field.wall_pressure(np.asarray(user.phy_pos, float), fwd,
                                       band=1.0, rollout=0.0))
    return out


def _heat():
    st = _state
    field = st["field"]
    acc = np.zeros(field.grid.shape[0])
    for user in st["users"].values():
        h = float(user.phy_heading)
        fwd = np.array([np.cos(h), np.sin(h)])
        acc += field.occupancy(np.asarray(user.phy_pos, float), fwd)
    nx, ny = field.shape
    return acc.reshape(nx, ny).T          # imshow: rows=y, cols=x


def _draw_virtual(axv):
    """右侧面板：pyrdw 虚拟场景 + 两人的虚拟轨迹与当前位置。

    注意：本仿真里虚拟位置是物理位移的镜像（无虚拟碰撞检测），
    轨迹形状与物理轨迹同构；这是已知的仿真保真度限制。
    """
    st = _state
    axv.clear()
    axv.set_aspect("equal")

    outer = None
    for is_out, poly in st["scene_polys"]:
        if is_out and outer is None:
            outer = poly
    if outer is not None:
        coords = list(outer.exterior.coords)
        axv.add_patch(MplPolygon(coords, closed=True, facecolor="#FBFCFC",
                                 edgecolor=WALL_COLOR, linewidth=2.5, zorder=1))
        minx, miny, maxx, maxy = outer.bounds
        axv.set_xlim(minx - 0.5, maxx + 0.5)
        axv.set_ylim(miny - 0.5, maxy + 0.5)
    for is_out, poly in st["scene_polys"]:
        if is_out:
            continue
        axv.add_patch(MplPolygon(list(poly.exterior.coords), closed=True,
                                 facecolor="#D5D8DC", edgecolor="#7F8C8D",
                                 linewidth=1.2, zorder=2))

    # 预设虚拟轨迹（虚线参考）
    for i, (name, vpath) in enumerate(st["virt_paths"].items()):
        color = USER_COLORS[i % len(USER_COLORS)]
        axv.plot([p[0] for p in vpath], [p[1] for p in vpath],
                 color=color, linewidth=1.0, linestyle="--",
                 alpha=0.45, zorder=2)

    for i, (name, trail) in enumerate(st["vir_trails"].items()):
        color = USER_COLORS[i % len(USER_COLORS)]
        if len(trail) >= 2:
            axv.plot([p[0] for p in trail], [p[1] for p in trail],
                     color=color, linewidth=1.2, alpha=0.55, zorder=3)
        user = st["users"][name]
        axv.add_patch(Circle((float(user.vir_pos[0]), float(user.vir_pos[1])),
                             USER_RADIUS, facecolor=color, edgecolor="white",
                             linewidth=1.5, zorder=4))

    axv.set_title(f"虚拟环境（pyrdw: {st['scene_name']}）", fontsize=12,
                  fontweight="bold")
    axv.set_xlabel("X (m)    虚拟位置 = 物理位移的镜像（已知仿真限制）",
                   fontsize=9)
    axv.set_ylabel("Y (m)", fontsize=9)
    axv.grid(True, alpha=0.12)


def draw_frame(ax, axv=None):
    st = _state
    ax.clear()
    w = h = st["room_size"]

    # 房间墙
    ax.add_patch(Rectangle((0, 0), w, h, fill=False,
                           edgecolor=WALL_COLOR, linewidth=3, zorder=6))

    # 背景：R2MPE 预测可达区域
    heat = _heat()
    if heat.max() > 1e-12:
        ax.imshow(heat, origin="lower", extent=(0, w, 0, h),
                  cmap="YlOrRd", alpha=0.5, zorder=0,
                  vmin=0.0, vmax=float(heat.max()))

    # 领地
    for i, sp in enumerate(st["subspaces"]):
        if i >= st["num_users"] or sp.is_empty:
            continue
        color = USER_COLORS[i % len(USER_COLORS)]
        ax.add_patch(MplPolygon(list(sp.exterior.coords), closed=True,
                                facecolor=color, edgecolor=color,
                                alpha=0.12, linewidth=1.6,
                                linestyle="--", zorder=2))

    # 快门
    for sh in st["shutters"]:
        if sh.is_empty:
            continue
        c = list(sh.coords)
        ax.plot([c[0][0], c[-1][0]], [c[0][1], c[-1][1]],
                color=SHUTTER_COLOR, linewidth=4, alpha=0.9, zorder=4,
                solid_capstyle="round")

    # 质心（控制器目标）
    for i, cent in enumerate(st["centroids"]):
        ax.plot(float(cent[0]), float(cent[1]), marker="x", markersize=9,
                markeredgewidth=2.5, color=USER_COLORS[i % len(USER_COLORS)],
                zorder=5)

    # 轨迹
    for i, (name, trail) in enumerate(st["trails"].items()):
        if len(trail) < 2:
            continue
        color = USER_COLORS[i % len(USER_COLORS)]
        xs = [p[0] for p in trail]
        ys = [p[1] for p in trail]
        ax.plot(xs, ys, color=color, linewidth=1.0, alpha=0.4, zorder=3)

    # 种子 + 偏移箭头 + 用户
    user_list = list(st["users"].values())
    for i, user in enumerate(user_list):
        color = USER_COLORS[i % len(USER_COLORS)]
        px, py = float(user.phy_pos[0]), float(user.phy_pos[1])
        sx, sy = float(st["seeds"][i][0]), float(st["seeds"][i][1])
        off = float(np.linalg.norm(st["offsets"][i])) if st["offsets"] is not None else 0.0

        # 种子（空心方块）
        ax.plot(sx, sy, marker="s", markersize=9, markerfacecolor="white",
                markeredgecolor=SEED_EDGE, markeredgewidth=2.0, zorder=7)
        # 偏移箭头（只有明显偏移才画）
        if off > 0.05:
            ax.annotate("", xy=(sx, sy), xytext=(px, py),
                        arrowprops=dict(arrowstyle="->", color=color,
                                        lw=2.0, alpha=0.85), zorder=7)
            ax.text((px + sx) / 2.0, (py + sy) / 2.0 + 0.25,
                    f"偏移 {off:.2f}m", fontsize=8, color=color,
                    fontweight="bold", zorder=8)

        # 重置闪烁
        if st["step"] - st["flash"][user.name] < RESET_FLASH_FRAMES:
            ax.add_patch(Circle((px, py), 1.1, fill=False, edgecolor="orange",
                                linewidth=3, alpha=0.9, zorder=8))

        # 前瞻点（机制 B：F-RDW 式力场前瞻）
        fl = st["frdw_lookahead"]
        if fl > 1e-9 and st["frdw_mu"] > 1e-9:
            fwd = user.phy_fwd
            lx = min(max(px + float(fwd[0]) * fl, 0.15), w - 0.15)
            ly = min(max(py + float(fwd[1]) * fl, 0.15), h - 0.15)
            ax.plot([px, lx], [py, ly], color=color, linewidth=1.1,
                    linestyle=":", alpha=0.75, zorder=6)
            ax.plot(lx, ly, marker="D", markersize=9, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=2.0,
                    linestyle="none", zorder=10)

        # 身体 + 朝向
        ax.add_patch(Circle((px, py), USER_RADIUS, facecolor=color,
                            edgecolor="white", linewidth=1.5, zorder=9))
        fwd = user.phy_fwd
        ax.arrow(px, py, float(fwd[0]) * 1.2, float(fwd[1]) * 1.2,
                 head_width=0.45, head_length=0.55, fc=color, ec=color,
                 linewidth=2.0, alpha=0.95, zorder=8)

    # HUD
    t = st["step"] / SIM_FPS
    total = sum(u.cumulative_resets for u in user_list)
    b = sum(u.cumulative_boundary_resets for u in user_list)
    s = sum(u.cumulative_shutter_resets for u in user_list)
    uu = sum(getattr(u, "cumulative_user_resets", 0) for u in user_list)
    mode_name = "R2MPE 预测式划分" if st["driver"] is not None else "几何 Voronoi（种子=位置）"
    if st["frdw_mu"] > 1e-9 and st["frdw_lookahead"] > 1e-9:
        gain_name = f"+ 预测增益 L={st['frdw_lookahead']:.1f}m μ={st['frdw_mu']:.2f}"
    else:
        gain_name = ""
    demo_tag = "[演示] " if (st["scripted"] or st["virt_paths"]) else ""
    ax.set_title(
        f"{demo_tag}{mode_name} {gain_name}   |   t = {t:5.1f}s   "
        f"|   T = {total}（边界 {b} + 快门 {s} + 用户 {uu}）",
        fontsize=12.5, fontweight="bold")

    if st["virt_paths"]:
        ax.text(0.5, 0.5, "演示模式\n虚拟：pyrdw 预设轨迹\n物理：我们的方法\n非正式实验结果",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=22, color="#C0392B", alpha=0.14,
                fontweight="bold", zorder=0, linespacing=1.4)
    elif st["scripted"]:
        ax.text(0.5, 0.5, "演示模式\n预设轨迹（绕过控制器）\n非实验结果",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=26, color="#C0392B", alpha=0.16,
                fontweight="bold", zorder=0, linespacing=1.4)

    pressures = _current_pressures()
    lines = ["用户    墙压 P   偏移"]
    for i, p in enumerate(pressures):
        off = float(np.linalg.norm(st["offsets"][i])) if st["offsets"] is not None else 0.0
        lines.append(f"U{i}     {p:.2f}     {off:.2f} m")
    ax.text(0.985, 0.985, "\n".join(lines), transform=ax.transAxes,
            fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#999999",
                      alpha=0.85), zorder=10)


    ax.set_xlim(-1.0, w + 1.0)
    ax.set_ylim(-1.0, h + 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel(f"X (m)    每 {REPARTITION_EVERY} 步重划分一次（{REPARTITION_EVERY / SIM_FPS:.2f}s）"
                  f"    走路 1.0 m/s", fontsize=10)
    ax.set_ylabel("Y (m)", fontsize=10)
    ax.grid(True, alpha=0.12)

    if axv is not None:
        _draw_virtual(axv)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="空间划分可视化（E1 真实流程）")
    ap.add_argument("--users", type=int, default=2)
    ap.add_argument("--room", type=float, default=10.0)
    ap.add_argument("--method", choices=["seed", "voronoi"], default="seed",
                    help="seed = R2MPE 预测偏移改种子；voronoi = 种子=位置")
    ap.add_argument("--beta", type=float, default=1.0,
                    help="--method seed 的偏移强度（偏移=beta*P，限 2m）")
    ap.add_argument("--controller", choices=["apf", "s2c"], default="apf")
    ap.add_argument("--frdw-lookahead", type=float, default=2.0,
                    help="预测增益的前瞻距离 L (m)；0 = 关闭增益")
    ap.add_argument("--frdw-mu", type=float, default=0.7,
                    help="预测增益混合权重 μ；0 = 关闭增益")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--duration", type=float, default=120.0, help="演示时长 (s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scripted", action="store_true",
                    help="按 SCRIPTED_PATHS 预设物理轨迹走（演示模式，绕过控制器转向）")
    ap.add_argument("--no-partition", action="store_true",
                    help="关闭划分（共享空间），用于对照：会看到用户碰撞")
    ap.add_argument("--virtual-scene", type=str, default=None,
                    help="pyrdw 场景 JSON 路径；--scripted 时默认用 pyrdwdata/vir/complex2000x2000.json")
    ap.add_argument("--virt-path", action="store_true",
                    help="虚拟路径跟随：虚拟人走 pyrdw 预计算轨迹，物理人被控制器掰弯（演示）")
    args = ap.parse_args()

    if args.virt_path and args.virtual_scene is None:
        args.virtual_scene = DEFAULT_VIRT_PATH_SCENE
    if args.scripted and args.virtual_scene is None:
        args.virtual_scene = DEFAULT_VIRTUAL_SCENE

    print("空间划分可视化")
    print(f"  用户数: {args.users}   房间: {args.room}m×{args.room}m")
    print(f"  划分:   {'R2MPE 种子偏移 (beta=%.1f)' % args.beta if args.method == 'seed' else '纯 Voronoi'}"
          + ("  [已关闭：共享空间]" if args.no_partition else ""))
    print(f"  控制器: {args.controller.upper()}")
    if args.frdw_mu > 1e-9 and args.frdw_lookahead > 1e-9:
        print(f"  增益:   预测增益 L={args.frdw_lookahead:.1f}m, μ={args.frdw_mu:.2f}")
    else:
        print("  增益:   关闭")
    if args.scripted:
        print("  轨迹:   手动预设（SCRIPTED_PATHS，演示模式）")
    print()

    build_scene(args)
    print("启动可视化窗口（关闭窗口结束）...\n")

    if args.virtual_scene:
        fig, (ax, axv) = plt.subplots(1, 2, figsize=(18, 9))
    else:
        fig, ax = plt.subplots(figsize=(10, 10))
        axv = None
    total_frames = int(args.duration * args.fps)
    sim_steps_per_frame = max(1, SIM_FPS // args.fps)   # 90/30 = 3 → 实时

    def animate(idx):
        for _ in range(sim_steps_per_frame):
            step_simulation()
        draw_frame(ax, axv)
        if idx % (args.fps * 10) == 0 and idx > 0:
            users = _state["users"].values()
            print(f"  [{idx / args.fps:5.1f}s] T={sum(u.cumulative_resets for u in users)} "
                  f"(B={sum(u.cumulative_boundary_resets for u in users)}, "
                  f"S={sum(u.cumulative_shutter_resets for u in users)}, "
                  f"U={sum(u.cumulative_user_resets for u in users)})")

    ani = animation.FuncAnimation(fig, animate, frames=total_frames,
                                  interval=int(1000 / args.fps),
                                  blit=False, repeat=False)
    plt.tight_layout()
    plt.show()

    users = list(_state["users"].values())
    print("\n" + "=" * 50)
    print("  演示结束 — 统计")
    print("=" * 50)
    print(f"  仿真时长:   {_state['step'] / SIM_FPS:.1f} s")
    print(f"  总重置 T:   {sum(u.cumulative_resets for u in users)}")
    for u in users:
        print(f"    {u.name}: {u.cumulative_resets:4d} 次 "
              f"(边界={u.cumulative_boundary_resets}, "
              f"快门={u.cumulative_shutter_resets}, "
              f"用户={u.cumulative_user_resets})")
    print("=" * 50)


if __name__ == "__main__":
    main()
