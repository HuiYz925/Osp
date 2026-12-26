#!/usr/bin/env python3
"""Main evaluation entry point for OSP experiments (E1, E2, E3).

Usage:
    python main_eval.py --experiment E1 --runs 10
"""

import argparse
import json
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from evaluation.batch_simulator import BatchSimulator
from evaluation.metrics import compute_aggregate_metrics, jains_fairness_index
from evaluation.stats_tests import run_statistical_pipeline
from evaluation.plotter import plot_total_resets_vs_users

from config.constants import (
    COMPARISON_METHODS,
    EXPERIMENT_RUNS,
    USER_COUNTS_GRADIENT,
)
from config.experiment_configs import EXPERIMENT_CONFIGS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


def run_experiment(exp_name: str, runs_per_config: int = 10,
                   policy_checkpoint: str = None, methods=None,
                   predictor_shape: str = "lemniscate",
                   predictor_trajectory: str = "linear",
                   predictor_horizon: float = 1.5,
                   user_counts=None,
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
                   frdw_mu: float = 0.0):
    """Run one of E1, E2, E3 experiments."""
    exp_cfg = EXPERIMENT_CONFIGS[exp_name]
    simulator = BatchSimulator(runs_per_config=runs_per_config)
    method_list = list(methods) if methods else list(exp_cfg.comparison_methods)
    user_counts = tuple(user_counts) if user_counts else USER_COUNTS_GRADIENT

    logger.info("Running %s: %d runs/config, users=%s, methods=%s, policy=%s",
                 exp_name, runs_per_config, user_counts, method_list,
                 policy_checkpoint or "geometric-placeholder")

    all_results = {}

    for method in method_list:
        logger.info("--- Method: %s ---", method)
        method_results = {}

        for room_size, max_users, room_label in exp_cfg.room_configs:
            for num_users in user_counts:
                if num_users > max_users:
                    continue

                # A trained OSP policy is fixed-size: its state/action dims
                # scale with num_users.  Accept a "{n}" placeholder so one
                # evaluation can pick the matching per-user-count checkpoint
                # (e.g. checkpoints/osp_n{n}.pt).
                ckpt = policy_checkpoint
                if ckpt and "{n}" in ckpt:
                    ckpt = ckpt.format(n=num_users)
                    if not os.path.exists(ckpt):
                        logger.warning(
                            "No policy for %d users at %s — using geometric placeholder",
                            num_users, ckpt,
                        )
                        ckpt = None

                logger.info("  Room %s (%g m), %d users", room_label, room_size, num_users)

                metrics_list = simulator.run_configuration(
                    method=method,
                    num_users=num_users,
                    room_size=room_size,
                    path_mode=exp_cfg.path_mode,
                    include_obstacles=exp_cfg.include_obstacles,
                    obstacle_list=getattr(exp_cfg, "obstacles", None),
                    seed=42,
                    policy_checkpoint=ckpt,
                    predictor_shape=predictor_shape,
                    predictor_trajectory=predictor_trajectory,
                    predictor_horizon=predictor_horizon,
                    r2mpe_band=r2mpe_band,
                    r2mpe_k=r2mpe_k,
                    r2mpe_rollout=r2mpe_rollout,
                    r2mpe_wcap=r2mpe_wcap,
                    r2mpe_ema=r2mpe_ema,
                    gain_threshold=gain_threshold,
                    gain_r_emerg=gain_r_emerg,
                    gain_mode=gain_mode,
                    gain_horizon=gain_horizon,
                    gain_hold=gain_hold,
                    gain_release=gain_release,
                    frdw_lookahead=frdw_lookahead,
                    frdw_mu=frdw_mu,
                )

                agg = compute_aggregate_metrics(metrics_list)
                key = f"{room_label}_{num_users}u"
                method_results[key] = {
                    "num_users": num_users,
                    "room_size": room_size,
                    **{k: v["mean"] for k, v in agg.items()},
                    **{f"{k}_std": v["std"] for k, v in agg.items()},
                }

                logger.info("    T=%.1f±%.1f, MDbR=%.1f±%.1f",
                            agg["total_resets"]["mean"], agg["total_resets"]["std"],
                            agg["MDbR"].get("mean", 0), agg["MDbR"].get("std", 0))

        all_results[method] = method_results

    # --- Statistical testing across methods ---
    for room_size, max_users, room_label in exp_cfg.room_configs:
        for num_users in USER_COUNTS_GRADIENT:
            if num_users > max_users:
                continue
            key = f"{room_label}_{num_users}u"
            data_dict = {}
            for method in method_list:
                if method in all_results and key in all_results[method]:
                    data_dict[method] = [all_results[method][key]["total_resets"]]

            if len(data_dict) >= 2:
                # Run stats on raw resets (simplified — using mean here, full would need raw)
                try:
                    stat_results = run_statistical_pipeline(data_dict)
                    logger.info("Stats for %s: %s test, p=%.4f",
                                 key, stat_results["test_type"],
                                 stat_results["omnibus_test"].get("p", float("nan")))
                except Exception as exc:
                    # Shapiro/ANOVA need ≥3 samples per group; with fewer
                    # runs, skip the stats block instead of crashing.
                    logger.warning("Stats skipped for %s: %s", key, exc)

    # --- Save the full per-room/per-method metrics (T, MDbR, walk, ...) ---
    metrics_path = f"{exp_name}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    logger.info("Saved per-configuration metrics to %s", metrics_path)

    # --- Plot results ---
    # Aggregate by num_users across rooms
    for method in all_results:
        user_data = {}
        for key, vals in all_results[method].items():
            nu = vals["num_users"]
            if nu not in user_data:
                user_data[nu] = {"resets": [], "mdbr": []}
            user_data[nu]["resets"].append(vals["total_resets"])
            user_data[nu]["mdbr"].append(vals.get("MDbR", 0))

        import numpy as np
        plot_data = {}
        for nu, v in sorted(user_data.items()):
            plot_data[nu] = {
                "mean": float(np.mean(v["resets"])),
                "std": float(np.std(v["resets"])),
            }
        all_results[method] = plot_data

    plot_total_resets_vs_users(
        all_results,
        title=f"{exp_name}: Total Resets vs. Users",
        save_path=f"{exp_name}_results.png",
    )

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Run OSP evaluation experiments")
    parser.add_argument("--experiment", "-e", choices=["E1", "E2", "E3"], default="E1",
                        help="Experiment to run")
    parser.add_argument("--runs", "-r", type=int, default=10,
                        help="Number of runs per configuration (paper: 100)")
    parser.add_argument("--policy-checkpoint", type=str, default=None,
                        help="Trained OSP policy checkpoint — when given, "
                             "OSP-* methods use the learned policy instead of "
                             "the geometric Voronoi placeholder")
    parser.add_argument("--output-dir", type=str, default="./results",
                        help="Output directory for plots and metrics")
    parser.add_argument("--methods", type=str, default=None,
                        help="Comma-separated method override, e.g. "
                             "'UP-S2C,OSP-S2C,PRED-S2C'. Defaults to the "
                             "experiment's comparison methods.")
    parser.add_argument("--user-counts", type=str, default=None,
                        help="Comma-separated subset of user counts, e.g. '3' "
                             "or '3,5'. Defaults to the paper gradient "
                             "(2,3,5,7,10), filtered by each room's capacity.")
    parser.add_argument("--predictor-shape", type=str, default="lemniscate",
                        choices=["lemniscate", "sector"],
                        help="Base shape of the PRED-* predictor")
    parser.add_argument("--predictor-trajectory", type=str, default="linear",
                        choices=["linear", "clothoid"],
                        help="Trajectory family of the PRED-* predictor")
    parser.add_argument("--predictor-horizon", type=float, default=1.5,
                        help="Prediction horizon in metres (paper: 1..5 m)")
    parser.add_argument("--r2mpe-band", type=float, default=1.0,
                        help="PRED-R2MPE-*: perimeter band width for wall "
                             "pressure (metres)")
    parser.add_argument("--r2mpe-k", type=float, default=5.0,
                        help="PRED-R2MPE-*: pressure -> power weight gain (m^2)")
    parser.add_argument("--r2mpe-rollout", type=float, default=0.0,
                        help="PRED-R2MPE-*: constant-velocity rollout for the "
                             "field anchor (seconds)")
    parser.add_argument("--r2mpe-wcap", type=float, default=1e9,
                        help="PRED-R2MPE-*: per-user |weight| cap (m^2)")
    parser.add_argument("--r2mpe-ema", type=float, default=0.0,
                        help="PRED-R2MPE-*: EMA factor smoothing weight "
                             "changes between re-partitions (0..1)")
    parser.add_argument("--gain-threshold", type=float, default=0.4,
                        help="PRED-GAIN-*: danger threshold for the "
                             "emergency steer override")
    parser.add_argument("--gain-r-emerg", type=float, default=7.5,
                        help="PRED-GAIN-*: emergency curvature radius (m); "
                             "< 7.5 bypasses the imperceptibility clamp")
    parser.add_argument("--gain-mode", type=str, default="constvel",
                        choices=["constvel", "r2mpe"],
                        help="PRED-GAIN-*: wall-risk estimator")
    parser.add_argument("--gain-horizon", type=float, default=3.0,
                        help="PRED-GAIN-*: seconds before impact at which "
                             "danger starts rising")
    parser.add_argument("--gain-hold", type=int, default=1,
                        help="PRED-GAIN-*: 1 = keep the override until "
                             "danger < --gain-release (hysteresis)")
    parser.add_argument("--gain-release", type=float, default=0.05,
                        help="PRED-GAIN-*: danger level at which a held "
                             "override releases")
    parser.add_argument("--frdw-lookahead", type=float, default=0.0,
                        help="F-APF-SC*: metres ahead (along the heading) at "
                             "which the APF field is evaluated a second time; "
                             "F-RDW F_t = lookahead / walk speed (1.0 m/s)")
    parser.add_argument("--frdw-mu", type=float, default=0.0,
                        help="F-APF-SC*: future-weight of the F-RDW blend "
                             "F = mu*F(future) + (1-mu)*F(current); 0 = vanilla")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    # Resolve before chdir(): the checkpoint path is relative to the repo root.
    # ``heuristic:<mode>:<magnitude>`` is a driver spec, not a file path.
    policy_checkpoint = args.policy_checkpoint
    if policy_checkpoint and not policy_checkpoint.startswith("heuristic:"):
        policy_checkpoint = os.path.abspath(policy_checkpoint)
    os.chdir(args.output_dir)

    methods = [m.strip() for m in args.methods.split(",")] if args.methods else None
    user_counts = ([int(u.strip()) for u in args.user_counts.split(",")]
                   if args.user_counts else None)
    results = run_experiment(args.experiment, runs_per_config=args.runs,
                             policy_checkpoint=policy_checkpoint,
                             methods=methods,
                             predictor_shape=args.predictor_shape,
                             predictor_trajectory=args.predictor_trajectory,
                             predictor_horizon=args.predictor_horizon,
                             user_counts=user_counts,
                             r2mpe_band=args.r2mpe_band,
                             r2mpe_k=args.r2mpe_k,
                             r2mpe_rollout=args.r2mpe_rollout,
                             r2mpe_wcap=args.r2mpe_wcap,
                             r2mpe_ema=args.r2mpe_ema,
                             gain_threshold=args.gain_threshold,
                             gain_r_emerg=args.gain_r_emerg,
                             gain_mode=args.gain_mode,
                             gain_horizon=args.gain_horizon,
                             gain_hold=bool(args.gain_hold),
                             gain_release=args.gain_release,
                             frdw_lookahead=args.frdw_lookahead,
                             frdw_mu=args.frdw_mu)
    print(f"\n{args.experiment} complete. Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
