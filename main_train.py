#!/usr/bin/env python3
"""Main training entry point for OSP agent.

Usage:
    python main_train.py --num-users 3 --room-size 20 --device cpu
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from training.trainer import OSPTrainer
from config.constants import TOTAL_TRAIN_EPISODES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="Train OSP agent")
    parser.add_argument("--num-users", type=int, default=3,
                        help="Number of concurrent users")
    parser.add_argument("--room-size", type=float, default=20.0,
                        help="Physical room size (m)")
    parser.add_argument("--total-episodes", type=int, default=TOTAL_TRAIN_EPISODES,
                        help="Total training episodes")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints",
                        help="Checkpoint save directory")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Torch device (cpu / cuda)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Run evaluation only (load checkpoint)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint path to load")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from checkpoint_dir state")
    parser.add_argument("--episode-steps", type=int, default=None,
                        help="Steps per training episode (default: EPISODE_STEPS=16200)")
    parser.add_argument("--local-controller", type=str, default="s2c",
                        choices=["s2c", "apf"],
                        help="RD controller used inside each sub-space "
                             "(the paper trains a separate policy per local "
                             "controller; must match the evaluation controller)")
    args = parser.parse_args()

    trainer_kwargs = dict(
        num_users=args.num_users,
        room_size=args.room_size,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        total_episodes=args.total_episodes,
        local_controller=args.local_controller,
    )
    if args.episode_steps is not None:
        trainer_kwargs["episode_steps"] = args.episode_steps

    trainer = OSPTrainer(**trainer_kwargs)

    if args.eval_only and args.checkpoint:
        trainer.agent.load(args.checkpoint)
        results = trainer.evaluate(num_episodes=10)
        print("Evaluation results:", results)
    else:
        summary = trainer.train(
            total_episodes=args.total_episodes,
            resume=args.resume,
        )
        print("Training complete!")
        print(f"  Episodes: {summary['total_episodes']}")
        print(f"  Total steps: {summary['total_steps']}")
        print(f"  Final α: {summary['final_alpha']:.4f}")


if __name__ == "__main__":
    main()
