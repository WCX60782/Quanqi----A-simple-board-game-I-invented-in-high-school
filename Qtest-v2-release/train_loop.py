#!/usr/bin/env python3
"""Automated Quanqi training loop.

Repeatedly runs `cycle` (self-play -> train -> evaluate) so each round
generates higher-quality data from the improving model, then measures the
final model's win rate with `arena`.

Usage (from the venv):
    python train_loop.py --rounds 10 --games 8 --simulations 256 --epochs 8

Useful flags:
    --rounds N         how many training cycles to run (default 10)
    --games N          self-play games per cycle (default 8)
    --simulations N    MCTS simulations per move (default 256)
    --epochs N         training epochs per cycle (default 8)
    --mode neural      self-play search mode (neural recommended)
    --arena-games N    games for the final win-rate measurement (default 8)
    --skip-arena       skip the final arena measurement
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / "313.venv" / "Scripts" / "python.exe"
QUANQI_ZERO = ROOT / "quanqi_zero.py"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "quanqi_zero.pt"


def run(command: list[str]) -> int:
    print(f"\n>>> {' '.join(command)}", flush=True)
    result = subprocess.run(command, cwd=ROOT)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--mode", choices=("rollout", "neural"), default="neural")
    parser.add_argument("--max-game-plies", type=int, default=80)
    parser.add_argument("--arena-games", type=int, default=8)
    parser.add_argument("--skip-arena", action="store_true")
    args = parser.parse_args()

    if args.rounds < 1:
        print("--rounds must be >= 1", file=sys.stderr)
        return 2
    if not VENV_PYTHON.exists():
        print(f"venv python not found: {VENV_PYTHON}", file=sys.stderr)
        return 2
    if not args.checkpoint.exists():
        print(f"checkpoint does not exist: {args.checkpoint}", file=sys.stderr)
        return 2

    started = time.perf_counter()
    for round_index in range(1, args.rounds + 1):
        print(
            f"\n########## 训练轮次 {round_index}/{args.rounds} "
            f"({args.games} 局, {args.simulations} 模拟, {args.epochs} epoch) ##########",
            flush=True,
        )
        code = run(
            [
                str(VENV_PYTHON),
                str(QUANQI_ZERO),
                "cycle",
                "--checkpoint", str(args.checkpoint),
                "--devices", args.devices,
                "--games", str(args.games),
                "--simulations", str(args.simulations),
                "--batch-size", str(args.batch_size),
                "--mode", args.mode,
                "--epochs", str(args.epochs),
                "--max-game-plies", str(args.max_game_plies),
            ]
        )
        if code != 0:
            print(f"cycle 第 {round_index} 轮失败 (exit={code})，已停止", file=sys.stderr)
            return code
        elapsed = time.perf_counter() - started
        print(f"\n>>> 第 {round_index} 轮完成，累计耗时 {elapsed / 60:.1f} 分钟", flush=True)

    if not args.skip_arena:
        print(
            f"\n########## 训练完成，测定双方胜率 (arena {args.arena_games} 局) ##########",
            flush=True,
        )
        code = run(
            [
                str(VENV_PYTHON),
                str(QUANQI_ZERO),
                "arena",
                "--checkpoint", str(args.checkpoint),
                "--devices", args.devices,
                "--games", str(args.arena_games),
                "--simulations", str(args.simulations),
                "--batch-size", str(args.batch_size),
                "--max-game-plies", str(args.max_game_plies),
            ]
        )
        if code != 0:
            print(f"arena 失败 (exit={code})", file=sys.stderr)
            return code

    print(f"\n全部完成。总耗时 {(time.perf_counter() - started) / 60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
