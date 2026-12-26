"""Batch simulation runner for OSP experiments E1/E2/E3.

Section 4.1 of Jeon et al. 2022.
Runs each method×room×users configuration for 100 independent trials,
collecting per-episode metrics for statistical analysis.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config.constants import (
    EXPERIMENT_RUNS,
    EPISODE_STEPS,
    COMPARISON_METHODS,
    USER_RADIUS,
)
from envs.physical_space import PhysicalSpace
from envs.virtual_space import VirtualSpace
from envs.user_kinematics import UserAgent, RESET_GRACE_FRAMES, _angle_diff
from envs.reset_executor import R2CResetExecutor, TwoOneTurnResetExecutor
from envs.rd_controllers.s2c import S2CController
from envs.rd_controllers.apf_sc import APFSCController
from envs.rd_controllers.arc import ARCController
from partitioning.uniform_partitioner import UniformPartitioner
from partitioning.voronoi_partitioner import VoronoiPartitioner
from partitioning.power_diagram import PowerDiagramPartitioner
from evaluation.metrics import compute_episode_metrics
from evaluation.osp_policy_driver import OSPPolicyDriver
from evaluation.heuristic_policy_driver import HeuristicPolicyDriver
from evaluation.r2mpe_seed_driver import R2MPESeedDriver
from evaluation.prediction_policy_driver import PredictionPolicyDriver
from evaluation.r2mpe_policy_driver import R2MPEPolicyDriver
from prediction.wall_risk_predictor import WallRiskPredictor
from envs.rd_controllers.emergency_steer import EmergencySteer

logger = logging.getLogger(__name__)

def _pick_21turn_direction(user: UserAgent, centroid: np.ndarray) -> float:
    """Choose the 90° turn direction (±1) whose final heading is closest
    to the direction toward *centroid*."""
    target = math.atan2(float(centroid[1] - user.phy_pos[1]),
                        float(centroid[0] - user.phy_pos[0]))
    h = user.phy_heading
    ccw = (h + math.pi / 2.0) % (2.0 * math.pi)
    cw = (h - math.pi / 2.0) % (2.0 * math.pi)
    if abs(_angle_diff(ccw, target)) <= abs(_angle_diff(cw, target)):
        return 1.0
    return -1.0


class BatchSimulator:
    """Run batch experiments for OSP method comparisons.

    Section 4.1 — each configuration is repeated EXPERIMENT_RUNS (100) times.
    """

    def __init__(self, runs_per_config: int = EXPERIMENT_RUNS):
        self.runs_per_config = runs_per_config

    # ------------------------------------------------------------------
    def run_configuration(
        self,
        method: str,
        num_users: int,
        room_size: float,
        path_mode: str = "large_exploration",
        include_obstacles: bool = False,
        obstacle_list: List[Tuple[float, float, float, float]] = None,
        seed: int = 42,
        policy_checkpoint: str = None,
        predictor_shape: str = "lemniscate",
        predictor_trajectory: str = "linear",
        predictor_horizon: float = 1.5,
        repartition_every: int = None,
        r2mpe_band: float = 1.0,
        r2mpe_k: float = 5.0,
        r2mpe_rollout: float = 0.0,
        r2mpe_wcap: float = 1e9,
        r2mpe_ema: float = 0.0,
        gain_threshold: float = 0.4,
        gain_r_emerg: float = 7.5,
        gain_mode: str = "constvel",
        gain_horizon: float = 3.0,
        gain_hold: bool = True,
        gain_release: float = 0.05,
        frdw_lookahead: float = 0.0,
        frdw_mu: float = 0.0,
    ) -> List[Dict[str, float]]:
        """Run one (method, room, users) config for ``runs_per_config`` trials.

        Returns
        -------
        list of per-episode metric dicts.
        """
        results = []
        rng = np.random.RandomState(seed)

        # Drivers:
        #   PRED-R2MPE-* -> R2MPE wall-pressure power weights, sites FIXED
        #                   (see evaluation/r2mpe_policy_driver.py)
        #   PRED-* -> short-term prediction (Hirt et al. 2022
        #             re-implementation, no training, see
        #             PredictionPolicyDriver)
        #   OSP-*  -> trained policy when a checkpoint is given, otherwise the
        #             geometric placeholder (seeds = current positions)
        # Dispatch order matters: PRED-R2MPE- must be checked before PRED-.
        policy_driver = None
        r2mpe_driver = None
        gain_cfg = None
        if method.startswith("PRED-GAIN-"):
            # Mechanism B (M3): no policy driver, no re-partition — the
            # base controller's space stays, only steering is overridden.
            gain_cfg = {
                "threshold": float(gain_threshold),
                "r_emerg": float(gain_r_emerg),
                "mode": gain_mode,
                "horizon": float(gain_horizon),
                "hold": bool(gain_hold),
                "release": float(gain_release),
            }
            logger.info(
                "Using wall-risk emergency steer for %s: threshold %.2f, "
                "r_emerg %.2f m, mode %s, horizon %.2f s, hold %s (release %.2f)",
                method, gain_threshold, gain_r_emerg, gain_mode, gain_horizon,
                gain_hold, gain_release,
            )
        elif method.startswith("F-APF-SC"):
            # F-RDW compliant mechanism B: continuous force blend inside the
            # controller, gains stay within the standard 7.5 m clamp.  No
            # trigger, no hold, no bypass.  (F-APF-SC = F-TAPF template on
            # the APF field: F = mu * F(pos + fwd*L) + (1-mu) * F(pos).)
            logger.info(
                "F-APF-SC predictive blend for %s: lookahead %.2f m, mu %.2f",
                method, frdw_lookahead, frdw_mu,
            )
        elif method.startswith("PRED-R2MPE-"):
            r2mpe_driver = R2MPEPolicyDriver(
                num_users, band=r2mpe_band, k=r2mpe_k, rollout=r2mpe_rollout,
                w_cap=r2mpe_wcap, ema=r2mpe_ema,
            )
            logger.info(
                "Using R2MPE wall-pressure weights for %s (%d users): "
                "band %.2f m, k %.2f, rollout %.2f s, cap %.2f m^2, ema %.2f",
                method, num_users, r2mpe_band, r2mpe_k, r2mpe_rollout,
                r2mpe_wcap, r2mpe_ema,
            )
        elif method.startswith("PRED-"):
            policy_driver = PredictionPolicyDriver(
                num_users,
                shape=predictor_shape,
                trajectory=predictor_trajectory,
                horizon=predictor_horizon,
            )
            logger.info(
                "Using short-term prediction for %s (%d users): %s/%s, horizon %.2f m",
                method, num_users, predictor_shape, predictor_trajectory,
                predictor_horizon,
            )
        elif policy_checkpoint and policy_checkpoint.startswith("r2mpeseed:"):
            # Mechanism A v2: R2MPE reachable region -> OSP-style seed
            # offsets.  r2mpeseed:<beta>:<max_offset_m>
            #   e.g. r2mpeseed:1.0:2.0
            parts = policy_checkpoint.split(":")
            beta = float(parts[1]) if len(parts) > 1 else 1.0
            max_off = float(parts[2]) if len(parts) > 2 else 2.0
            if method.startswith(("OSP-", "PRED-")):
                policy_driver = R2MPESeedDriver(
                    num_users, beta=beta, max_offset=max_off)
                logger.info(
                    "Using R2MPE seed offsets for %s (%d users): "
                    "beta %.2f, max %.2f m",
                    method, num_users, beta, max_off,
                )
            else:
                logger.warning(
                    "R2MPE seed offsets only apply to OSP-*/PRED-* methods; "
                    "%s ignores them", method,
                )
        elif policy_checkpoint and policy_checkpoint.startswith("heuristic:"):
            # Diagnostic ceiling test: hand rule instead of the network.
            #   heuristic:<mode>:<magnitude_m>   e.g. heuristic:forward:1.5
            parts = policy_checkpoint.split(":")
            mode = parts[1] if len(parts) > 1 else "zero"
            magnitude = float(parts[2]) if len(parts) > 2 else 1.0
            if method.startswith(("OSP-", "PRED-")):
                policy_driver = HeuristicPolicyDriver(
                    num_users, mode=mode, magnitude=magnitude,
                )
                logger.info(
                    "Using heuristic offsets for %s (%d users): %s, %.2f m",
                    method, num_users, mode, magnitude,
                )
            else:
                logger.warning(
                    "Heuristic offsets only apply to OSP-*/PRED-* methods; "
                    "%s ignores them", method,
                )
        elif policy_checkpoint and method.startswith("OSP-"):
            policy_driver = OSPPolicyDriver(policy_checkpoint, num_users)
            logger.info("Using trained policy for %s (%d users): %s",
                        method, num_users, policy_checkpoint)

        for run in range(self.runs_per_config):
            run_seed = rng.randint(0, 2**31 - 1)
            metrics = self._run_single_episode(
                method=method,
                num_users=num_users,
                room_size=room_size,
                path_mode=path_mode,
                include_obstacles=include_obstacles,
                obstacle_list=obstacle_list,
                seed=run_seed,
                policy_driver=policy_driver,
                r2mpe_driver=r2mpe_driver,
                repartition_every=repartition_every,
                gain_cfg=gain_cfg,
                frdw_lookahead=frdw_lookahead,
                frdw_mu=frdw_mu,
            )
            results.append(metrics)

        return results

    # ------------------------------------------------------------------
    def _run_single_episode(
        self,
        method: str,
        num_users: int,
        room_size: float,
        path_mode: str,
        include_obstacles: bool,
        obstacle_list: Optional[List],
        seed: int,
        policy_driver: Optional["OSPPolicyDriver"] = None,
        r2mpe_driver: Optional[R2MPEPolicyDriver] = None,
        repartition_every: Optional[int] = None,
        gain_cfg: Optional[Dict[str, float]] = None,
        frdw_lookahead: float = 0.0,
        frdw_mu: float = 0.0,
    ) -> Dict[str, float]:
        """Run one episode with the given configuration."""
        run_rng = np.random.RandomState(seed)

        obstacles = obstacle_list if include_obstacles else None

        # Create physical space
        phy = PhysicalSpace(width=room_size, height=room_size, obstacles=obstacles)
        vir = VirtualSpace(width=100.0, height=100.0, obstacles=obstacles)

        # Mechanism B (M3): wall-risk predictor + emergency steer override.
        steer = None
        if gain_cfg is not None:
            predictor = WallRiskPredictor(phy.walkable_area, mode=gain_cfg["mode"],
                                          horizon=gain_cfg["horizon"])
            steer = EmergencySteer(predictor,
                                   danger_threshold=gain_cfg["threshold"],
                                   r_emerg=gain_cfg["r_emerg"],
                                   hold=gain_cfg["hold"],
                                   release_danger=gain_cfg["release"])

        # Select partitioner
        if method.startswith("UP-"):
            partitioner = UniformPartitioner(max_iter=30)
        elif method.startswith("PRED-R2MPE-"):
            partitioner = PowerDiagramPartitioner()
        elif method.startswith("PRED-GAIN-"):
            partitioner = None  # gain arm: same (shared) space as its base controller
        elif method.startswith(("OSP-", "PRED-")):
            partitioner = VoronoiPartitioner()
        else:
            partitioner = None  # shared space — no partition

        # Select controller
        if "S2C" in method:
            # F-S2C* passes the F-RDW blend through (0/0 = vanilla).
            controller = S2CController(
                prediction_lookahead=frdw_lookahead,
                prediction_mu=frdw_mu,
            )
        elif "APF-SC" in method:
            # F-APF-SC* passes the F-RDW blend through (0/0 = vanilla).
            controller = APFSCController(
                prediction_lookahead=frdw_lookahead,
                prediction_mu=frdw_mu,
            )
        elif "ARC" in method:
            controller = ARCController(osp_mode=method.startswith("OSP-"))
        else:
            controller = S2CController()

        # Select reset executor
        if method.startswith("S2C") and include_obstacles:
            reset_ex = TwoOneTurnResetExecutor()
        else:
            reset_ex = R2CResetExecutor()

        # Create users
        users = {}
        for i in range(num_users):
            name = f"user_{i}"
            pp = phy.random_interior_point(run_rng)
            ph = run_rng.uniform(0, 2 * np.pi)
            vp = vir.random_interior_point(run_rng)
            vh = run_rng.uniform(0, 2 * np.pi)

            u = UserAgent(
                name=name,
                init_phy_pos=(pp.x, pp.y),
                init_phy_heading=ph,
                init_vir_pos=(vp.x, vp.y),
                init_vir_heading=vh,
            )
            u.reset()
            u.current_target = vir.generate_next_target(
                u.vir_point, (1.0, 0.0), mode=path_mode, rng=run_rng,
            )
            users[name] = u

        user_list = list(users.values())

        # Run partition (static for UP; dynamic for OSP)
        room_poly = phy.walkable_area
        if partitioner is not None:
            if method.startswith("UP-"):
                subspaces, shutters, centroids = partitioner.partition(
                    room_poly, num_users, rng=run_rng,
                )
            else:
                # OSP / PRED: initial partition from user positions
                seeds = np.array([[u.phy_pos[0], u.phy_pos[1]] for u in user_list])
                part_kwargs = {}
                if r2mpe_driver is not None:
                    part_kwargs["weights"] = r2mpe_driver.get_weights(users, phy)
                subspaces, shutters, centroids = partitioner.partition(
                    room_poly, num_users, seed_points=seeds, **part_kwargs,
                )
                if policy_driver is not None:
                    policy_driver.reset(users, phy, vir, subspaces, centroids)
                if r2mpe_driver is not None:
                    r2mpe_driver.reset(users, phy, vir, subspaces, centroids)
            phy.set_shutters(shutters)
        else:
            subspaces = [room_poly] * num_users
            centroids = [np.array([room_poly.centroid.x, room_poly.centroid.y])] * num_users
            shutters = []

        # Run episode
        grace_frames = {u.name: 0 for u in user_list}
        walk_acc = {u.name: 0.0 for u in user_list}
        # Re-partition cadence: the trained-policy loop re-partitions every step,
        # the geometric placeholder every 30 steps.  ``repartition_every`` lets a
        # caller pin the cadence for both, which is required to compare the
        # PRED-* and OSP-* drivers without confounding cadence with prediction.
        if repartition_every is None:
            every = 1 if policy_driver is not None else 30
        else:
            every = max(1, int(repartition_every))
        for step in range(EPISODE_STEPS):
            # Dynamic OSP re-partition: geometric placeholder every 30 steps,
            # or every step when driven by the trained policy (as in training).
            # PRED-GAIN- has no partitioner and never re-partitions.
            if method.startswith(("OSP-", "PRED-")) and \
                    not method.startswith("PRED-GAIN-") and (
                every == 1 or (step % every == 0 and step > 0)
            ):
                seeds = np.array([[u.phy_pos[0], u.phy_pos[1]] for u in user_list])
                if policy_driver is not None:
                    offsets = policy_driver.get_offsets(
                        users, phy, vir, subspaces, centroids)
                    seeds = seeds + offsets
                part_kwargs = {}
                if r2mpe_driver is not None:
                    part_kwargs["weights"] = r2mpe_driver.get_weights(users, phy)
                subspaces, shutters, centroids = partitioner.partition(
                    room_poly, num_users, seed_points=seeds, **part_kwargs,
                )
                phy.set_shutters(shutters)

            # Wall-risk prediction for the frame (all users at once).
            risk = None
            if steer is not None:
                positions = np.array([u.phy_pos for u in user_list])
                headings = np.array([u.phy_heading for u in user_list])
                risk = steer.predictor.predict(positions, headings)

            for i, user in enumerate(user_list):
                sub = subspaces[i] if i < len(subspaces) else room_poly
                cent = centroids[i] if i < len(centroids) else centroids[0]

                # ARC-M uses other_users for inter-user avoidance; the other
                # controllers accept and ignore the keyword (Section 4.1).
                controller.apply(user, sub, cent, shutter_edges=shutters,
                                 other_users=user_list)
                if steer is not None:
                    steer.apply(user, float(risk.danger[i]),
                                float(risk.safe_heading[i]))
                user.step()
                walk_acc[user.name] += user.vir_walk_distance

                if not user.is_resetting:
                    # Post-reset grace: let the user walk away from the wall
                    # before collisions are re-evaluated (see GRACE_FRAMES).
                    if grace_frames[user.name] > 0:
                        grace_frames[user.name] -= 1
                    else:
                        collided, ctype = phy.check_any_collision(user.phy_point)
                        if collided:
                            # trigger_reset() is the single counting point.
                            if i < len(centroids):
                                if isinstance(reset_ex, TwoOneTurnResetExecutor):
                                    # 2:1-Turn rotates a fixed 90° — pick the
                                    # direction ending closer to facing the
                                    # sub-space centroid.
                                    reset_ex.trigger(
                                        user,
                                        turn_direction=_pick_21turn_direction(user, cent),
                                    )
                                else:
                                    reset_ex.trigger(user, centroids[i], ctype)
                            grace_frames[user.name] = RESET_GRACE_FRAMES

                if user.current_target is not None:
                    if vir.is_target_reached(user.vir_point, user.current_target):
                        user.targets_collected += 1
                        user.current_target = vir.generate_next_target(
                            user.vir_point, tuple(user.vir_fwd),
                            mode=path_mode, rng=run_rng,
                        )

            # --- Inter-user collision (user reset) ---
            # Section 3.2 / 4.1: T = boundary + shutter + USER resets.  The
            # paper's reason for partitioning is that shutters make user
            # collisions impossible, while space-sharing methods (S2C,
            # APF-SC, ARC-M) cannot prevent them.  Without this check users
            # walk straight through each other and sharing looks free, which
            # inverts the paper's conclusion.  Two body circles (radius
            # USER_RADIUS) touch at 2·USER_RADIUS.
            #
            # Only ONE user of the pair is reset (the one with fewer resets
            # so far).  Resetting both stalls the pair in place — they then
            # re-collide as soon as the grace period ends — and the paper's
            # fairness term R_d presupposes per-user reset counts, i.e. a
            # collision costs one user a reset, not both.
            min_sep = 2.0 * USER_RADIUS
            for i in range(num_users - 1):
                ui = user_list[i]
                if ui.is_resetting or grace_frames[ui.name] > 0:
                    continue
                for j in range(i + 1, num_users):
                    uj = user_list[j]
                    if uj.is_resetting or grace_frames[uj.name] > 0:
                        continue
                    if float(np.linalg.norm(ui.phy_pos - uj.phy_pos)) >= min_sep:
                        continue
                    k = i if ui.cumulative_resets <= uj.cumulative_resets else j
                    uk = user_list[k]
                    cent_k = centroids[k] if k < len(centroids) else centroids[0]
                    if isinstance(reset_ex, TwoOneTurnResetExecutor):
                        reset_ex.trigger(
                            uk,
                            turn_direction=_pick_21turn_direction(uk, cent_k),
                            reset_type="user",
                        )
                    else:
                        reset_ex.trigger(uk, cent_k, reset_type="user")
                    grace_frames[uk.name] = RESET_GRACE_FRAMES

        # Compute metrics
        metrics = compute_episode_metrics(
            per_user_resets=[u.cumulative_resets for u in user_list],
            per_user_boundary_resets=[u.cumulative_boundary_resets for u in user_list],
            per_user_shutter_resets=[u.cumulative_shutter_resets for u in user_list],
            per_user_virtual_walk=[walk_acc[u.name] for u in user_list],
            per_user_user_resets=[u.cumulative_user_resets for u in user_list],
        )
        if steer is not None:
            # Diagnostic: how often the emergency steer actually fired
            # (ignored by compute_aggregate_metrics and _baseline_eval).
            metrics["gain_overrides"] = steer.n_overrides
        return metrics
