#!/usr/bin/env python3
"""Self-play, train, and evaluate a compact policy/value network for Quanqi."""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import math
import multiprocessing as mp
import os
import queue
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from quanqi_mcts_gpu import (
    BLACK,
    CENTER,
    RULES_ID,
    SIZE,
    WHITE,
    GameState,
    cross_moves,
    gpu_rollouts,
    load_tree_extension,
    neighbor_count,
    other_player,
)


DEFAULT_CHECKPOINT = Path(__file__).with_name("checkpoints") / "quanqi_zero.pt"
DEFAULT_DATA_DIR = Path(__file__).with_name("data")
FEATURE_BASIC = "basic"
FEATURE_ROUTES = "routes_v1"
FEATURE_PLANES = {FEATURE_BASIC: 4, FEATURE_ROUTES: 8}


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = max(1, channels // 8)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.norm1(self.conv1(inputs)))
        return F.relu(inputs + self.norm2(self.conv2(hidden)))


class QuanqiNet(nn.Module):
    def __init__(
        self,
        channels: int = 64,
        blocks: int = 4,
        value_pooling: str = "active",
        feature_set: str = FEATURE_BASIC,
    ) -> None:
        super().__init__()
        if value_pooling not in ("active", "full"):
            raise ValueError(f"unknown value pooling: {value_pooling}")
        if feature_set not in FEATURE_PLANES:
            raise ValueError(f"unknown feature set: {feature_set}")
        self.value_pooling = value_pooling
        self.feature_set = feature_set
        groups = max(1, channels // 8)
        self.stem = nn.Sequential(
            nn.Conv2d(
                FEATURE_PLANES[feature_set], channels, 3, padding=1, bias=False
            ),
            nn.GroupNorm(groups, channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.policy = nn.Conv2d(channels, 1, 1)
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 16, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.tower(self.stem(inputs))
        policy = self.policy(hidden).flatten(1)
        value_map = self.value_conv(hidden)
        if self.value_pooling == "active":
            active = inputs[:, :3].any(dim=1, keepdim=True).to(value_map.dtype)
            value_hidden = (value_map * active).sum(dim=(2, 3)) / active.sum(
                dim=(2, 3)
            ).clamp_min(1.0)
        else:
            value_hidden = value_map.mean(dim=(2, 3))
        value = self.value_fc(value_hidden).squeeze(1)
        return policy, value


def route_feature_planes(
    current: torch.Tensor,
    opponent: torch.Tensor,
    legal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    current_degree = neighbor_count(current)
    opponent_degree = neighbor_count(opponent)

    # A move is a junction entry if the new stone has at least three routes,
    # or if it raises an adjacent degree-two stone to the required third route.
    current_entry = legal & (
        (current_degree >= 3)
        | (neighbor_count(current & (current_degree == 2)) > 0)
    )
    opponent_entry = legal & (
        (opponent_degree >= 3)
        | (neighbor_count(opponent & (opponent_degree == 2)) > 0)
    )
    return (
        (current_degree * current).float() / 4.0,
        (opponent_degree * opponent).float() / 4.0,
        current_entry.float(),
        opponent_entry.float(),
    )


def encode_boards(
    boards: torch.Tensor,
    players: torch.Tensor,
    feature_set: str = FEATURE_BASIC,
) -> torch.Tensor:
    if feature_set not in FEATURE_PLANES:
        raise ValueError(f"unknown feature set: {feature_set}")
    current = boards == players[:, None, None]
    opponent = boards == (3 - players)[:, None, None]
    occupied = boards != 0
    geometric = ~occupied & (neighbor_count(occupied) > 0)
    # A plus of five same-colour stones is forbidden for both players.
    legal = geometric & ~cross_moves(current)
    black_to_move = (players == BLACK)[:, None, None].expand_as(current)
    basic = torch.stack((current, opponent, legal, black_to_move), dim=1).float()
    if feature_set == FEATURE_BASIC:
        return basic
    return torch.cat(
        (basic, torch.stack(route_feature_planes(current, opponent, legal), dim=1)),
        dim=1,
    )


def policy_probabilities(
    logits: torch.Tensor, features: torch.Tensor
) -> torch.Tensor:
    legal = features[:, 2].flatten(1).bool()
    masked = logits.masked_fill(~legal, -1.0e9)
    return torch.softmax(masked, dim=1)


def load_model(checkpoint: Path, device: torch.device) -> QuanqiNet:
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        saved_rules = str(payload.get("rules_id", "v1"))
        if saved_rules != RULES_ID:
            raise RuntimeError(
                f"checkpoint {checkpoint} was trained under rules '{saved_rules}' "
                f"but the current code implements rules '{RULES_ID}'. "
                "Refusing to load a model trained under different rules."
            )
        architecture = payload.get("architecture", {})
        model = QuanqiNet(
            channels=int(architecture.get("channels", 64)),
            blocks=int(architecture.get("blocks", 4)),
            value_pooling=str(architecture.get("value_pooling", "full")),
            feature_set=str(architecture.get("feature_set", FEATURE_BASIC)),
        )
        state_dict = payload["model"] if "model" in payload else payload
        model.load_state_dict(state_dict)
    else:
        model = QuanqiNet()
    model.to(device)
    return model


def create_initial_checkpoint(checkpoint: Path, seed: int) -> None:
    if checkpoint.exists():
        return
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = QuanqiNet()
    torch.save(
        {
            "model": model.state_dict(),
            "iteration": 0,
            "seed": seed,
            "rules_id": RULES_ID,
            "architecture": {
                "channels": 64,
                "blocks": 4,
                "value_pooling": "active",
                "feature_set": FEATURE_BASIC,
            },
        },
        checkpoint,
    )


def migrate_route_checkpoint(source: Path, destination: Path) -> None:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    architecture = payload.get("architecture", {})
    source_feature_set = str(architecture.get("feature_set", FEATURE_BASIC))
    if source_feature_set != FEATURE_BASIC:
        raise ValueError(
            f"route migration requires a basic checkpoint, got {source_feature_set}"
        )
    source_model = QuanqiNet(
        channels=int(architecture.get("channels", 64)),
        blocks=int(architecture.get("blocks", 4)),
        value_pooling=str(architecture.get("value_pooling", "full")),
        feature_set=FEATURE_BASIC,
    )
    source_state = payload["model"] if "model" in payload else payload
    source_model.load_state_dict(source_state)
    route_model = QuanqiNet(
        channels=source_model.stem[0].out_channels,
        blocks=len(source_model.tower),
        value_pooling=source_model.value_pooling,
        feature_set=FEATURE_ROUTES,
    )
    route_state = route_model.state_dict()
    for name, value in source_model.state_dict().items():
        if name == "stem.0.weight":
            route_state[name].zero_()
            route_state[name][:, : FEATURE_PLANES[FEATURE_BASIC]].copy_(value)
        else:
            route_state[name].copy_(value)
    route_model.load_state_dict(route_state)

    destination.parent.mkdir(parents=True, exist_ok=True)
    migrated = dict(payload)
    migrated["model"] = route_model.state_dict()
    migrated["rules_id"] = RULES_ID
    migrated["architecture"] = {
        "channels": route_model.stem[0].out_channels,
        "blocks": len(route_model.tower),
        "value_pooling": route_model.value_pooling,
        "feature_set": FEATURE_ROUTES,
    }
    migrated["migrated_from"] = str(source)
    torch.save(migrated, destination)

    boards = torch.zeros((2, SIZE, SIZE), dtype=torch.uint8)
    boards[:, CENTER, CENTER] = WHITE
    boards[0, CENTER + 1, CENTER] = BLACK
    boards[1, CENTER, CENTER + 1] = BLACK
    players = torch.tensor((BLACK, WHITE), dtype=torch.uint8)
    source_model.eval()
    route_model.eval()
    with torch.inference_mode():
        old_policy, old_value = source_model(
            encode_boards(boards, players, FEATURE_BASIC)
        )
        new_policy, new_value = route_model(
            encode_boards(boards, players, FEATURE_ROUTES)
        )
    policy_difference = (old_policy - new_policy).abs().max().item()
    value_difference = (old_value - new_value).abs().max().item()
    if policy_difference > 1.0e-6 or value_difference > 1.0e-6:
        raise RuntimeError(
            "checkpoint migration changed initial outputs: "
            f"policy={policy_difference} value={value_difference}"
        )
    print(
        f"migrated source={source} destination={destination} "
        f"feature_set={FEATURE_ROUTES} policy_max_diff={policy_difference:.3g} "
        f"value_max_diff={value_difference:.3g}"
    )


def immediate_wins(state: GameState, player: int) -> list[tuple[int, int]]:
    # Under v2 only BLACK completing a ring is an immediate win; WHITE's ring
    # opens the 5-round extension instead, so it is not an immediate win.
    wins: list[tuple[int, int]] = []
    for move in state.legal_moves(player):
        state.play(move, player)
        won = state.has_ring(player) and player == BLACK
        state.undo(move)
        if won:
            wins.append(move)
    return wins


def fallback_move(
    state: GameState, player: int, rng: random.Random
) -> tuple[int, int]:
    wins = immediate_wins(state, player)
    if wins:
        return rng.choice(wins)
    opponent_wins = immediate_wins(state, other_player(player))
    # Only an opponent threat the current player may actually occupy is a
    # playable block. A threat that is illegal for us (e.g. it would form a
    # forbidden cross, as in the reported (31,28) case) must never be returned.
    blockable = [move for move in opponent_wins if state.is_legal(move, player)]
    if blockable:
        return rng.choice(blockable)
    return rng.choice(state.legal_moves(player))


@torch.inference_mode()
def neural_search(
    model: QuanqiNet,
    extension,
    history: list[tuple[int, int]],
    simulations: int,
    batch_size: int,
    device: torch.device,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_fraction: float,
    rng: np.random.Generator,
) -> dict:
    tree = extension.NeuralTree(history, c_puct, 1.0, True)
    root_evaluated = False
    while tree.completed() < simulations:
        completed_before = tree.completed()
        requested = min(batch_size, simulations - tree.completed())
        board_array, player_array = tree.select_batch(requested)
        if not len(board_array):
            if tree.completed() > completed_before:
                continue
            raise RuntimeError("neural MCTS could not select or resolve a leaf")
        boards = torch.as_tensor(board_array, device=device, dtype=torch.uint8)
        players = torch.as_tensor(player_array, device=device, dtype=torch.uint8)
        features = encode_boards(boards, players, model.feature_set)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits, values = model(features)
        probabilities = policy_probabilities(logits.float(), features)
        probability_array = probabilities.float().cpu().numpy()

        if not root_evaluated:
            legal = probability_array[0] > 0
            legal_count = int(legal.sum())
            if legal_count:
                noise = rng.dirichlet(np.full(legal_count, dirichlet_alpha))
                probability_array[0, legal] = (
                    (1.0 - dirichlet_fraction) * probability_array[0, legal]
                    + dirichlet_fraction * noise
                )
            root_evaluated = True
        tree.evaluate_batch(
            probability_array.astype(np.float32, copy=False),
            values.float().cpu().numpy(),
        )
    return dict(tree.results())


@torch.inference_mode()
def neural_search_many(
    model: QuanqiNet,
    extension,
    histories: list[list[tuple[int, int]]],
    simulations: int,
    batch_size: int,
    device: torch.device,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_fraction: float,
    rng: np.random.Generator,
) -> list[dict]:
    trees = []
    for history in histories:
        try:
            trees.append(extension.NeuralTree(history, c_puct, 1.0, True))
        except RuntimeError as error:
            raise RuntimeError(f"{error} (history: {history})") from error
    root_evaluated = [False] * len(trees)
    while True:
        active = [index for index, tree in enumerate(trees) if tree.completed() < simulations]
        if not active:
            break

        board_parts: list[np.ndarray] = []
        player_parts: list[np.ndarray] = []
        segments: list[tuple[int, int, int]] = []
        capacity = batch_size
        completed_before = sum(tree.completed() for tree in trees)
        for position, tree_index in enumerate(active):
            if capacity <= 0:
                break
            tree = trees[tree_index]
            slots = len(active) - position
            quota = max(1, capacity // slots)
            requested = min(quota, simulations - tree.completed())
            boards, players = tree.select_batch(requested)
            count = len(boards)
            if not count:
                continue
            start = sum(len(part) for part in board_parts)
            board_parts.append(boards)
            player_parts.append(players)
            segments.append((tree_index, start, start + count))
            capacity -= count

        if not board_parts:
            completed_after = sum(tree.completed() for tree in trees)
            if completed_after > completed_before:
                continue
            raise RuntimeError("batched neural MCTS could not select or resolve a leaf")

        board_array = np.concatenate(board_parts)
        player_array = np.concatenate(player_parts)
        boards = torch.as_tensor(board_array, device=device, dtype=torch.uint8)
        players = torch.as_tensor(player_array, device=device, dtype=torch.uint8)
        features = encode_boards(boards, players, model.feature_set)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits, values = model(features)
        probabilities = policy_probabilities(logits.float(), features)
        probability_array = probabilities.cpu().numpy()
        value_array = values.float().cpu().numpy()

        for tree_index, start, end in segments:
            if not root_evaluated[tree_index]:
                legal = probability_array[start] > 0
                legal_count = int(legal.sum())
                if legal_count:
                    noise = rng.dirichlet(np.full(legal_count, dirichlet_alpha))
                    probability_array[start, legal] = (
                        (1.0 - dirichlet_fraction) * probability_array[start, legal]
                        + dirichlet_fraction * noise
                    )
                root_evaluated[tree_index] = True
            trees[tree_index].evaluate_batch(
                probability_array[start:end].astype(np.float32, copy=False),
                value_array[start:end],
            )
    return [dict(tree.results()) for tree in trees]


@torch.inference_mode()
def rollout_search(
    extension,
    history: list[tuple[int, int]],
    simulations: int,
    batch_size: int,
    rollout_plies: int,
    device: torch.device,
    generator: torch.Generator,
    seed: int,
) -> dict:
    tree = extension.GpuTree(history, math.sqrt(2.0), 1.0, seed, True)
    while tree.completed() < simulations:
        requested = min(batch_size, simulations - tree.completed())
        boards, players = tree.select_batch(requested)
        if len(boards):
            winners = gpu_rollouts(
                boards, players, device, rollout_plies, generator
            )
            tree.backup_batch(winners)
    return dict(tree.results())


def visit_policy(result: dict) -> np.ndarray:
    policy = np.zeros(SIZE * SIZE, dtype=np.float32)
    for child in result["children"]:
        x, y = child["move"]
        policy[x * SIZE + y] = child["visits"]
    total = policy.sum()
    if total:
        policy /= total
    return policy


def select_action(
    policy: np.ndarray,
    state: GameState,
    player: int,
    ply: int,
    temperature_plies: int,
    rng: np.random.Generator,
    python_rng: random.Random,
) -> tuple[int, int]:
    if policy.sum() <= 0:
        return fallback_move(state, player, python_rng)
    if ply < temperature_plies:
        index = int(rng.choice(SIZE * SIZE, p=policy / policy.sum()))
    else:
        index = int(np.argmax(policy))
    return index // SIZE, index % SIZE


def best_search_move(
    result: dict,
    state: GameState,
    player: int,
    python_rng: random.Random,
) -> tuple[int, int]:
    children = [child for child in result["children"] if child["visits"] > 0]
    if not children:
        return fallback_move(state, player, python_rng)
    completed = max(
        1,
        int(result.get("completed", sum(child["visits"] for child in children))),
    )
    minimum_visits = max(1, math.isqrt(completed))
    candidates = [
        child for child in children if child["visits"] >= minimum_visits
    ]
    if not candidates:
        candidates = children

    def current_player_value(child: dict) -> float:
        black_value = child["value_sum"] / child["visits"]
        return black_value if player == BLACK else -black_value

    selected = max(
        candidates,
        key=lambda child: (current_player_value(child), child["visits"]),
    )
    return tuple(selected["move"])


def state_from_history(
    history: list[tuple[int, int]],
) -> tuple[GameState, int]:
    state = GameState()
    player = BLACK
    for move in history:
        if not state.is_legal(move, player):
            raise ValueError(f"illegal history move {move}")
        state.play(move, player)
        result = state.result_after_play(player)
        if result is not None:
            raise ValueError(f"history already ended at {move}")
        player = other_player(player)
    return state, player


def move_creates_fork(
    state: GameState, player: int, move: tuple[int, int]
) -> tuple[bool, list[tuple[int, int]]]:
    state.play(move, player)
    try:
        if state.has_ring(player) or immediate_wins(state, other_player(player)):
            return False, []
        threats = immediate_wins(state, player)
        return len(threats) >= 2, threats
    finally:
        state.undo(move)


def forking_moves(
    state: GameState, player: int
) -> list[tuple[int, int]]:
    return [
        move
        for move in state.legal_moves(player)
        if move_creates_fork(state, player, move)[0]
    ]


@dataclass
class SelfPlayConfig:
    device: str
    games: int
    simulations: int
    batch_size: int
    rollout_plies: int
    max_game_plies: int
    temperature_plies: int
    c_puct: float
    checkpoint: str
    mode: str
    seed: int


@dataclass
class ArenaConfig:
    device: str
    game_indices: list[int]
    simulations: int
    batch_size: int
    rollout_plies: int
    max_game_plies: int
    c_puct: float
    checkpoint: str
    seed: int
    progress_path: str


@dataclass
class ModelArenaConfig:
    device: str
    game_indices: list[int]
    simulations: int
    batch_size: int
    max_game_plies: int
    opening_plies: int
    c_puct: float
    new_checkpoint: str
    old_checkpoint: str
    seed: int


def batched_neural_games(
    config: SelfPlayConfig,
    model: QuanqiNet,
    extension,
    rng: np.random.Generator,
    python_rng: random.Random,
) -> tuple[list[tuple[np.ndarray, int, np.ndarray, int]], list[dict]]:
    games = [
        {
            "state": GameState(),
            "history": [],
            "player": BLACK,
            "winner": 0,
            "examples": [],
            "done": False,
        }
        for _ in range(config.games)
    ]

    for ply in range(config.max_game_plies):
        active = [index for index, game in enumerate(games) if not game["done"]]
        if not active:
            break
        results = neural_search_many(
            model,
            extension,
            [games[index]["history"] for index in active],
            config.simulations,
            config.batch_size,
            torch.device(config.device),
            config.c_puct,
            0.3,
            0.25,
            rng,
        )
        for game_index, result in zip(active, results, strict=True):
            game = games[game_index]
            state = game["state"]
            player = game["player"]
            policy = visit_policy(result)
            move = select_action(
                policy,
                state,
                player,
                ply,
                config.temperature_plies,
                rng,
                python_rng,
            )
            # Safety: never let a move the rules consider illegal enter the
            # game history; report full context if the tree generated one.
            if not state.is_legal(move, player):
                raise RuntimeError(
                    f"self-play generated illegal move {move} for "
                    f"{'white' if player == WHITE else 'black'} at ply {ply} "
                    f"history={game['history']} "
                    f"legal={sorted(state.legal_moves(player))}"
                )
            if policy.sum() <= 0:
                policy[move[0] * SIZE + move[1]] = 1.0
            game["examples"].append(
                (state.board.copy(), player, policy.astype(np.float16))
            )
            state.play(move, player)
            game["history"].append(move)
            result = state.result_after_play(player)
            if result is not None:
                game["winner"] = result
                game["done"] = True
            else:
                game["player"] = other_player(player)

    examples: list[tuple[np.ndarray, int, np.ndarray, int]] = []
    summaries: list[dict] = []
    for game_index, game in enumerate(games):
        winner = game["winner"]
        for board, player, policy in game["examples"]:
            value = 0 if winner == 0 else 1 if winner == player else -1
            examples.append((board, player, policy, value))
        summaries.append(
            {
                "game": game_index,
                "winner": winner,
                "plies": len(game["history"]),
            }
        )
    return examples, summaries


def self_play_worker(config: SelfPlayConfig, output: mp.Queue) -> None:
    device = torch.device(config.device)
    torch.cuda.set_device(device)
    extension = load_tree_extension()
    model = load_model(Path(config.checkpoint), device)
    model.eval()
    rng = np.random.default_rng(config.seed)
    python_rng = random.Random(config.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)

    boards: list[np.ndarray] = []
    players: list[int] = []
    policies: list[np.ndarray] = []
    values: list[int] = []
    game_summaries: list[dict] = []
    started = time.perf_counter()

    if config.mode == "neural":
        examples, game_summaries = batched_neural_games(
            config, model, extension, rng, python_rng
        )
        for board, example_player, policy, value in examples:
            boards.append(board)
            players.append(example_player)
            policies.append(policy)
            values.append(value)

    for game_index in range(config.games if config.mode == "rollout" else 0):
        state = GameState()
        history: list[tuple[int, int]] = []
        player = BLACK
        examples: list[tuple[np.ndarray, int, np.ndarray]] = []
        winner = 0

        for ply in range(config.max_game_plies):
            result = rollout_search(
                extension,
                history,
                config.simulations,
                config.batch_size,
                config.rollout_plies,
                device,
                generator,
                config.seed + game_index * 1009 + ply,
            )
            policy = visit_policy(result)
            move = select_action(
                policy,
                state,
                player,
                ply,
                config.temperature_plies,
                rng,
                python_rng,
            )
            if policy.sum() <= 0:
                policy[move[0] * SIZE + move[1]] = 1.0
            examples.append((state.board.copy(), player, policy.astype(np.float16)))
            state.play(move, player)
            history.append(move)
            result = state.result_after_play(player)
            if result is not None:
                winner = result
                break
            player = other_player(player)

        for board, example_player, policy in examples:
            boards.append(board)
            players.append(example_player)
            policies.append(policy)
            values.append(
                0 if winner == 0 else 1 if winner == example_player else -1
            )
        game_summaries.append(
            {
                "game": game_index,
                "winner": winner,
                "plies": len(examples),
            }
        )

    handle, temporary_path = tempfile.mkstemp(
        prefix="quanqi-selfplay-", suffix=".npz"
    )
    os.close(handle)
    np.savez_compressed(
        temporary_path,
        boards=np.stack(boards).astype(np.uint8),
        players=np.asarray(players, dtype=np.uint8),
        policies=np.stack(policies).astype(np.float16),
        values=np.asarray(values, dtype=np.int8),
    )
    output.put(
        {
            "path": temporary_path,
            "device": config.device,
            "seconds": time.perf_counter() - started,
            "games": game_summaries,
        }
    )


def arena_worker(config: ArenaConfig, output: mp.Queue) -> None:
    device = torch.device(config.device)
    torch.cuda.set_device(device)
    extension = load_tree_extension()
    model = load_model(Path(config.checkpoint), device)
    model.eval()
    rng = np.random.default_rng(config.seed)
    python_rng = random.Random(config.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)
    summaries: list[dict] = []
    started = time.perf_counter()

    for game_index in config.game_indices:
        neural_color = BLACK if game_index % 2 == 0 else WHITE
        state = GameState()
        history: list[tuple[int, int]] = []
        player = BLACK
        winner = 0

        for ply in range(config.max_game_plies):
            if player == neural_color:
                result = neural_search(
                    model,
                    extension,
                    history,
                    config.simulations,
                    config.batch_size,
                    device,
                    config.c_puct,
                    0.3,
                    0.0,
                    rng,
                )
            else:
                result = rollout_search(
                    extension,
                    history,
                    config.simulations,
                    config.batch_size,
                    config.rollout_plies,
                    device,
                    generator,
                    config.seed + game_index * 1009 + ply,
                )
            policy = visit_policy(result)
            move = select_action(
                policy, state, player, ply, 0, rng, python_rng
            )
            state.play(move, player)
            history.append(move)
            result = state.result_after_play(player)
            if result is not None:
                winner = result
                break
            player = other_player(player)
        summaries.append(
            {
                "game": game_index,
                "neural_color": neural_color,
                "winner": winner,
                "plies": len(history),
            }
        )
        with open(config.progress_path, "a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "game": game_index,
                        "neural_color": neural_color,
                        "winner": winner,
                        "plies": len(history),
                        "device": config.device,
                    }
                )
                + "\n"
            )
        try:
            output.put(
                ("progress", game_index, winner, len(history), neural_color),
                timeout=2,
            )
        except queue.Full:
            pass
    output.put(("done", config.device, summaries, time.perf_counter() - started))


def model_arena_worker(config: ModelArenaConfig, output: mp.Queue) -> None:
    device = torch.device(config.device)
    torch.cuda.set_device(device)
    extension = load_tree_extension()
    new_model = load_model(Path(config.new_checkpoint), device)
    old_model = load_model(Path(config.old_checkpoint), device)
    new_model.eval()
    old_model.eval()
    rng = np.random.default_rng(config.seed)
    summaries: list[dict] = []
    started = time.perf_counter()

    for game_index in config.game_indices:
        new_color = BLACK if game_index % 2 == 0 else WHITE
        state = GameState()
        history: list[tuple[int, int]] = []
        player = BLACK
        winner = 0
        opening_rng = random.Random(config.seed + (game_index // 2) * 1009)
        for _ in range(config.opening_plies):
            legal = sorted(state.legal_moves(player))
            weights = [
                1
                + 4 * state.adjacent_count(move, player) ** 2
                + 2 * state.adjacent_count(move, other_player(player))
                for move in legal
            ]
            move = opening_rng.choices(legal, weights=weights, k=1)[0]
            state.play(move, player)
            history.append(move)
            player = other_player(player)
        python_rng = random.Random(config.seed + game_index * 7919)
        for _ply in range(config.max_game_plies - len(history)):
            model = new_model if player == new_color else old_model
            result = neural_search(
                model,
                extension,
                history,
                config.simulations,
                config.batch_size,
                device,
                config.c_puct,
                0.3,
                0.0,
                rng,
            )
            move = best_search_move(result, state, player, python_rng)
            state.play(move, player)
            history.append(move)
            result = state.result_after_play(player)
            if result is not None:
                winner = result
                break
            player = other_player(player)
        summaries.append(
            {
                "game": game_index,
                "new_color": new_color,
                "winner": winner,
                "plies": len(history),
            }
        )
    output.put(
        {
            "device": config.device,
            "seconds": time.perf_counter() - started,
            "games": summaries,
        }
    )


def generate_self_play(arguments: argparse.Namespace) -> Path:
    checkpoint = Path(arguments.checkpoint)
    create_initial_checkpoint(checkpoint, arguments.seed)
    devices = [f"cuda:{item.strip()}" for item in arguments.devices.split(",")]
    context = mp.get_context("spawn")
    output: mp.Queue = context.Queue()
    base = arguments.games // len(devices)
    remainder = arguments.games % len(devices)
    processes: list[mp.Process] = []
    started = time.perf_counter()

    for index, device in enumerate(devices):
        games = base + (1 if index < remainder else 0)
        if games == 0:
            continue
        config = SelfPlayConfig(
            device=device,
            games=games,
            simulations=arguments.simulations,
            batch_size=arguments.batch_size,
            rollout_plies=arguments.rollout_plies,
            max_game_plies=arguments.max_game_plies,
            temperature_plies=arguments.temperature_plies,
            c_puct=arguments.c_puct,
            checkpoint=str(checkpoint),
            mode=arguments.mode,
            seed=arguments.seed + index * 1_000_003,
        )
        process = context.Process(target=self_play_worker, args=(config, output))
        process.start()
        processes.append(process)

    results = []
    deadline = time.monotonic() + 7200
    while len(results) < len(processes):
        try:
            results.append(output.get(timeout=5))
            continue
        except queue.Empty:
            failed = [process for process in processes if process.exitcode not in (None, 0)]
            if failed:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise RuntimeError(
                    f"self-play worker exited with {failed[0].exitcode}"
                )
            if time.monotonic() >= deadline:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise RuntimeError("self-play worker timed out")
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"self-play worker exited with {process.exitcode}")

    arrays = [np.load(result["path"]) for result in results]
    boards = np.concatenate([array["boards"] for array in arrays])
    players = np.concatenate([array["players"] for array in arrays])
    policies = np.concatenate([array["policies"] for array in arrays])
    values = np.concatenate([array["values"] for array in arrays])
    for array in arrays:
        array.close()
    for result in results:
        os.unlink(result["path"])

    data_dir = Path(arguments.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / f"selfplay_{arguments.mode}_{int(time.time())}.npz"
    np.savez_compressed(
        output_path,
        boards=boards,
        players=players,
        policies=policies,
        values=values,
    )
    black_wins = sum(
        game["winner"] == BLACK for result in results for game in result["games"]
    )
    white_wins = sum(
        game["winner"] == WHITE for result in results for game in result["games"]
    )
    draws = arguments.games - black_wins - white_wins
    average_plies = np.mean(
        [game["plies"] for result in results for game in result["games"]]
    )
    print(
        f"self_play mode={arguments.mode} games={arguments.games} examples={len(boards)} "
        f"black_wins={black_wins} white_wins={white_wins} draws={draws} "
        f"average_plies={average_plies:.2f} seconds={time.perf_counter() - started:.2f}"
    )
    print(f"data={output_path}")
    return output_path


def _load_arena_progress(path: Path) -> list[dict]:
    games: list[dict] = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    games.append(json.loads(line))
    return games


def _print_arena_summary(games: list[dict], started: float) -> None:
    if not games:
        print("arena games=0 (no completed games)")
        return
    neural_wins = sum(
        game["winner"] != 0 and game["winner"] == game["neural_color"]
        for game in games
    )
    rollout_wins = sum(
        game["winner"] != 0 and game["winner"] != game["neural_color"]
        for game in games
    )
    draws = len(games) - neural_wins - rollout_wins
    neural_as_black = [game for game in games if game["neural_color"] == BLACK]
    neural_as_white = [game for game in games if game["neural_color"] == WHITE]
    black_role_wins = sum(game["winner"] == BLACK for game in neural_as_black)
    white_role_wins = sum(game["winner"] == WHITE for game in neural_as_white)
    print(
        f"arena games={len(games)} neural_wins={neural_wins} "
        f"rollout_wins={rollout_wins} draws={draws} "
        f"neural_as_black={black_role_wins}/{len(neural_as_black)} "
        f"neural_as_white={white_role_wins}/{len(neural_as_white)} "
        f"average_plies={np.mean([game['plies'] for game in games]):.2f} "
        f"seconds={time.perf_counter() - started:.2f}"
    )


def run_arena(arguments: argparse.Namespace) -> None:
    checkpoint = Path(arguments.checkpoint)
    if not checkpoint.exists():
        raise RuntimeError(f"checkpoint does not exist: {checkpoint}")
    devices = [f"cuda:{item.strip()}" for item in arguments.devices.split(",")]
    assignments: list[list[int]] = [[] for _ in devices]
    for game_index in range(arguments.games):
        assignments[game_index % len(devices)].append(game_index)

    progress_path = Path(arguments.data_dir) / "arena_progress.txt"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text("", encoding="utf-8")

    context = mp.get_context("spawn")
    output: mp.Queue = context.Queue()
    processes: list[mp.Process] = []
    started = time.perf_counter()
    for index, (device, game_indices) in enumerate(zip(devices, assignments, strict=True)):
        if not game_indices:
            continue
        config = ArenaConfig(
            device=device,
            game_indices=game_indices,
            simulations=arguments.simulations,
            batch_size=arguments.batch_size,
            rollout_plies=arguments.rollout_plies,
            max_game_plies=arguments.max_game_plies,
            c_puct=arguments.c_puct,
            checkpoint=str(checkpoint),
            seed=arguments.seed + index * 1_000_003,
            progress_path=str(progress_path),
        )
        process = context.Process(target=arena_worker, args=(config, output))
        process.start()
        processes.append(process)

    done_workers = 0
    last_report = 0.0
    try:
        while done_workers < len(processes):
            try:
                message = output.get(timeout=5)
            except queue.Empty:
                failed = [
                    process
                    for process in processes
                    if process.exitcode not in (None, 0)
                ]
                if failed:
                    print(
                        f"[arena] worker exited with {failed[0].exitcode}, "
                        "saving partial results..."
                    )
                    break
                if time.monotonic() - last_report >= 30:
                    games = _load_arena_progress(progress_path)
                    wins = sum(
                        g["winner"] != 0 and g["winner"] == g["neural_color"]
                        for g in games
                    )
                    losses = sum(
                        g["winner"] != 0 and g["winner"] != g["neural_color"]
                        for g in games
                    )
                    print(
                        f"[progress] completed={len(games)}/{arguments.games} "
                        f"neural={wins} rollout={losses} "
                        f"draws={len(games) - wins - losses}"
                    )
                    last_report = time.monotonic()
                continue
            if message[0] == "progress":
                continue
            if message[0] == "done":
                done_workers += 1
                print(
                    f"[worker done] {message[1]} games={len(message[2])} "
                    f"seconds={message[3]:.1f}"
                )
    except KeyboardInterrupt:
        print("\n[arena] interrupted, saving partial results...")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()

    games = _load_arena_progress(progress_path)
    _print_arena_summary(games, started)
    if len(games) < arguments.games:
        print(
            f"[arena] WARNING: only {len(games)}/{arguments.games} games "
            f"completed (partial result); see {progress_path}"
        )


def run_model_arena(arguments: argparse.Namespace) -> dict[str, int | float]:
    new_checkpoint = Path(arguments.checkpoint)
    old_checkpoint = Path(arguments.opponent_checkpoint)
    for checkpoint in (new_checkpoint, old_checkpoint):
        if not checkpoint.exists():
            raise RuntimeError(f"checkpoint does not exist: {checkpoint}")
    devices = [f"cuda:{item.strip()}" for item in arguments.devices.split(",")]
    assignments: list[list[int]] = [[] for _ in devices]
    for game_index in range(arguments.games):
        assignments[game_index % len(devices)].append(game_index)

    context = mp.get_context("spawn")
    output: mp.Queue = context.Queue()
    processes: list[mp.Process] = []
    started = time.perf_counter()
    for index, (device, game_indices) in enumerate(zip(devices, assignments, strict=True)):
        if not game_indices:
            continue
        config = ModelArenaConfig(
            device=device,
            game_indices=game_indices,
            simulations=arguments.simulations,
            batch_size=arguments.batch_size,
            max_game_plies=arguments.max_game_plies,
            opening_plies=arguments.opening_plies,
            c_puct=arguments.c_puct,
            new_checkpoint=str(new_checkpoint),
            old_checkpoint=str(old_checkpoint),
            seed=arguments.seed,
        )
        process = context.Process(target=model_arena_worker, args=(config, output))
        process.start()
        processes.append(process)

    results = []
    deadline = time.monotonic() + 7200
    while len(results) < len(processes):
        try:
            results.append(output.get(timeout=5))
            continue
        except queue.Empty:
            failed = [process for process in processes if process.exitcode not in (None, 0)]
            if failed:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise RuntimeError(
                    f"checkpoint arena worker exited with {failed[0].exitcode}"
                )
            if time.monotonic() >= deadline:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise RuntimeError("checkpoint arena worker timed out")
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(
                f"checkpoint arena worker exited with {process.exitcode}"
            )

    games = [game for result in results for game in result["games"]]
    new_wins = sum(
        game["winner"] != 0 and game["winner"] == game["new_color"]
        for game in games
    )
    old_wins = sum(
        game["winner"] != 0 and game["winner"] != game["new_color"]
        for game in games
    )
    draws = len(games) - new_wins - old_wins
    new_as_black = [game for game in games if game["new_color"] == BLACK]
    new_as_white = [game for game in games if game["new_color"] == WHITE]
    black_wins = sum(game["winner"] == BLACK for game in new_as_black)
    white_wins = sum(game["winner"] == WHITE for game in new_as_white)
    print(
        f"checkpoint_arena games={len(games)} new_wins={new_wins} "
        f"old_wins={old_wins} draws={draws} "
        f"new_as_black={black_wins}/{len(new_as_black)} "
        f"new_as_white={white_wins}/{len(new_as_white)} "
        f"average_plies={np.mean([game['plies'] for game in games]):.2f} "
        f"seconds={time.perf_counter() - started:.2f}"
    )
    return {
        "games": len(games),
        "new_wins": new_wins,
        "old_wins": old_wins,
        "draws": draws,
        "new_as_black": black_wins,
        "new_as_white": white_wins,
        "average_plies": float(np.mean([game["plies"] for game in games])),
    }


def run_league_training(arguments: argparse.Namespace) -> None:
    checkpoint = Path(arguments.checkpoint)
    if not checkpoint.exists():
        raise RuntimeError(f"checkpoint does not exist: {checkpoint}")
    checkpoint_dir = checkpoint.parent / "league"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    candidate = checkpoint_dir / "candidate.pt"
    started = time.monotonic()
    deadline = started + arguments.hours * 3600.0
    existing_cycles = []
    for path in checkpoint_dir.glob("cycle_*.pt"):
        try:
            existing_cycles.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    cycle = max(existing_cycles, default=0)
    promotions = 0

    while time.monotonic() < deadline:
        cycle += 1
        cycle_started = time.monotonic()
        cycle_seed = arguments.seed + cycle * 1_000_003
        print(
            f"league_cycle={cycle} phase=self_play "
            f"elapsed={time.monotonic() - started:.1f}"
        )
        self_play_arguments = argparse.Namespace(
            checkpoint=str(checkpoint),
            data_dir=arguments.data_dir,
            devices=arguments.devices,
            games=arguments.games_per_cycle,
            simulations=arguments.simulations,
            batch_size=arguments.batch_size,
            rollout_plies=64,
            max_game_plies=arguments.max_game_plies,
            temperature_plies=arguments.temperature_plies,
            c_puct=arguments.c_puct,
            mode="neural",
            seed=cycle_seed,
        )
        generate_self_play(self_play_arguments)

        shutil.copy2(checkpoint, candidate)
        replay_paths = sorted(
            Path(arguments.data_dir).glob("*.npz"),
            key=lambda path: path.stat().st_mtime,
        )[-arguments.replay_files :]
        print(
            f"league_cycle={cycle} phase=train replay_files={len(replay_paths)}"
        )
        training_arguments = argparse.Namespace(
            checkpoint=str(candidate),
            devices=arguments.train_device,
            epochs=arguments.epochs,
            train_batch_size=arguments.train_batch_size,
            learning_rate=arguments.learning_rate,
            value_weight=arguments.value_weight,
            validation_fraction=arguments.validation_fraction,
            seed=cycle_seed,
        )
        train_model(training_arguments, replay_paths)

        print(f"league_cycle={cycle} phase=arena")
        arena_arguments = argparse.Namespace(
            checkpoint=str(candidate),
            opponent_checkpoint=str(checkpoint),
            devices=arguments.devices,
            games=arguments.arena_games,
            simulations=arguments.arena_simulations,
            batch_size=arguments.arena_batch_size,
            max_game_plies=arguments.max_game_plies,
            opening_plies=arguments.opening_plies,
            c_puct=arguments.c_puct,
            seed=cycle_seed + 17,
        )
        result = run_model_arena(arena_arguments)
        promoted = result["new_wins"] > result["old_wins"]
        snapshot = checkpoint_dir / (
            f"cycle_{cycle:03d}_new_{result['new_wins']}_old_{result['old_wins']}.pt"
        )
        shutil.copy2(candidate, snapshot)
        if promoted:
            shutil.copy2(candidate, checkpoint)
            promotions += 1
        cycle_seconds = time.monotonic() - cycle_started
        print(
            f"league_cycle={cycle} promoted={str(promoted).lower()} "
            f"cycle_seconds={cycle_seconds:.1f} total_promotions={promotions} "
            f"snapshot={snapshot}"
        )

        remaining = deadline - time.monotonic()
        if remaining < cycle_seconds * 0.8:
            print(
                f"league_stop=insufficient_time remaining={max(0.0, remaining):.1f} "
                f"last_cycle_seconds={cycle_seconds:.1f}"
            )
            break
        time.sleep(5.0)

    print(
        f"league_complete cycles={cycle} promotions={promotions} "
        f"seconds={time.monotonic() - started:.1f} checkpoint={checkpoint}"
    )


def run_route_experiment(arguments: argparse.Namespace) -> None:
    baseline = Path(arguments.baseline_checkpoint)
    if not baseline.exists():
        raise RuntimeError(f"baseline checkpoint does not exist: {baseline}")
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = output_dir / "route_candidate.pt"
    if candidate.exists():
        raise RuntimeError(
            f"experiment candidate already exists: {candidate}; "
            "use a new output directory"
        )
    migrate_route_checkpoint(baseline, candidate)

    started = time.monotonic()
    results: list[dict[str, int | float]] = []
    for cycle in range(1, arguments.cycles + 1):
        cycle_started = time.monotonic()
        cycle_seed = arguments.seed + cycle * 1_000_003
        print(f"route_cycle={cycle} phase=self_play")
        self_play_arguments = argparse.Namespace(
            checkpoint=str(candidate),
            data_dir=arguments.data_dir,
            devices=arguments.devices,
            games=arguments.games_per_cycle,
            simulations=arguments.simulations,
            batch_size=arguments.batch_size,
            rollout_plies=64,
            max_game_plies=arguments.max_game_plies,
            temperature_plies=arguments.temperature_plies,
            c_puct=arguments.c_puct,
            mode="neural",
            seed=cycle_seed,
        )
        generate_self_play(self_play_arguments)

        replay_paths = sorted(
            Path(arguments.data_dir).glob("*.npz"),
            key=lambda path: path.stat().st_mtime,
        )[-arguments.replay_files :]
        print(
            f"route_cycle={cycle} phase=train replay_files={len(replay_paths)}"
        )
        training_arguments = argparse.Namespace(
            checkpoint=str(candidate),
            devices=arguments.train_device,
            epochs=arguments.epochs,
            train_batch_size=arguments.train_batch_size,
            learning_rate=arguments.learning_rate,
            value_weight=arguments.value_weight,
            validation_fraction=arguments.validation_fraction,
            seed=cycle_seed,
        )
        train_model(training_arguments, replay_paths)

        print(f"route_cycle={cycle} phase=arena baseline={baseline}")
        arena_arguments = argparse.Namespace(
            checkpoint=str(candidate),
            opponent_checkpoint=str(baseline),
            devices=arguments.devices,
            games=arguments.arena_games,
            simulations=arguments.arena_simulations,
            batch_size=arguments.arena_batch_size,
            max_game_plies=arguments.max_game_plies,
            opening_plies=arguments.opening_plies,
            c_puct=arguments.c_puct,
            seed=cycle_seed + 17,
        )
        result = run_model_arena(arena_arguments)
        results.append(result)
        snapshot = output_dir / (
            f"cycle_{cycle:03d}_new_{result['new_wins']}_old_{result['old_wins']}.pt"
        )
        shutil.copy2(candidate, snapshot)
        print(
            f"route_cycle={cycle} complete=true "
            f"beats_baseline={str(result['new_wins'] > result['old_wins']).lower()} "
            f"seconds={time.monotonic() - cycle_started:.1f} snapshot={snapshot}"
        )

    score_summary = ",".join(
        f"{index + 1}:{result['new_wins']}-{result['old_wins']}"
        for index, result in enumerate(results)
    )
    print(
        f"route_experiment_complete cycles={arguments.cycles} "
        f"scores={score_summary} seconds={time.monotonic() - started:.1f} "
        f"candidate={candidate} baseline={baseline}"
    )


class SelfPlayDataset(Dataset):
    def __init__(self, paths: list[Path]) -> None:
        arrays = [np.load(path) for path in paths]
        self.boards = np.concatenate([array["boards"] for array in arrays])
        self.players = np.concatenate([array["players"] for array in arrays])
        self.policies = np.concatenate([array["policies"] for array in arrays])
        self.values = np.concatenate([array["values"] for array in arrays])
        for array in arrays:
            array.close()

    def __len__(self) -> int:
        return len(self.boards)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.boards[index]),
            torch.tensor(self.players[index], dtype=torch.uint8),
            torch.from_numpy(self.policies[index].astype(np.float32)),
            torch.tensor(self.values[index], dtype=torch.float32),
        )


def augment_batch(
    boards: torch.Tensor, policies: torch.Tensor, transform: int
) -> tuple[torch.Tensor, torch.Tensor]:
    policy_boards = policies.view(-1, SIZE, SIZE)
    rotations = transform % 4
    if rotations:
        boards = torch.rot90(boards, rotations, dims=(1, 2))
        policy_boards = torch.rot90(policy_boards, rotations, dims=(1, 2))
    if transform >= 4:
        boards = torch.flip(boards, dims=(2,))
        policy_boards = torch.flip(policy_boards, dims=(2,))
    return boards, policy_boards.flatten(1)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    feature_set: str,
) -> tuple[float, float]:
    model.eval()
    policy_total = 0.0
    value_total = 0.0
    count = 0
    with torch.inference_mode():
        for boards, players, target_policy, target_value in loader:
            boards = boards.to(device, non_blocking=True)
            players = players.to(device, non_blocking=True)
            target_policy = target_policy.to(device, non_blocking=True)
            target_value = target_value.to(device, non_blocking=True)
            features = encode_boards(boards, players, feature_set)
            logits, values = model(features)
            logits = logits.masked_fill(~features[:, 2].flatten(1).bool(), -1.0e9)
            policy_loss = -(target_policy * F.log_softmax(logits, dim=1)).sum(dim=1)
            value_loss = F.mse_loss(values, target_value, reduction="none")
            policy_total += policy_loss.sum().item()
            value_total += value_loss.sum().item()
            count += len(boards)
    return policy_total / max(1, count), value_total / max(1, count)


def train_model(arguments: argparse.Namespace, paths: list[Path] | None = None) -> None:
    if paths is None:
        matched: list[str] = []
        for pattern in arguments.data:
            matched.extend(glob.glob(pattern))
        paths = sorted({Path(path) for path in matched})
    if not paths:
        raise RuntimeError("no self-play data files matched")

    checkpoint = Path(arguments.checkpoint)
    create_initial_checkpoint(checkpoint, arguments.seed)
    dataset = SelfPlayDataset(paths)
    validation_size = max(1, int(len(dataset) * arguments.validation_fraction))
    training_size = len(dataset) - validation_size
    if training_size <= 0:
        raise RuntimeError("not enough examples for a training split")
    generator = torch.Generator().manual_seed(arguments.seed)
    training, validation = random_split(
        dataset, [training_size, validation_size], generator=generator
    )
    training_loader = DataLoader(
        training,
        batch_size=arguments.train_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    validation_loader = DataLoader(
        validation,
        batch_size=arguments.train_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )

    training_devices = getattr(arguments, "train_device", arguments.devices)
    device_ids = [int(item.strip()) for item in training_devices.split(",")]
    device = torch.device(f"cuda:{device_ids[0]}")
    model = load_model(checkpoint, device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    iteration = int(payload.get("iteration", 0))
    trainable: nn.Module = model
    if len(device_ids) > 1:
        trainable = nn.DataParallel(model, device_ids=device_ids)
    optimizer = torch.optim.AdamW(
        trainable.parameters(), lr=arguments.learning_rate, weight_decay=1.0e-4
    )
    scaler = torch.amp.GradScaler("cuda")
    started = time.perf_counter()
    best_score = math.inf
    best_epoch = 0
    best_validation = (math.inf, math.inf)
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, arguments.epochs + 1):
        trainable.train()
        running_policy = 0.0
        running_value = 0.0
        seen = 0
        for boards, players, target_policy, target_value in training_loader:
            transform = random.randrange(8)
            boards, target_policy = augment_batch(boards, target_policy, transform)
            boards = boards.to(device, non_blocking=True)
            players = players.to(device, non_blocking=True)
            target_policy = target_policy.to(device, non_blocking=True)
            target_value = target_value.to(device, non_blocking=True)
            features = encode_boards(boards, players, model.feature_set)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, values = trainable(features)
                logits = logits.masked_fill(
                    ~features[:, 2].flatten(1).bool(), -1.0e4
                )
                policy_loss = -(
                    target_policy * F.log_softmax(logits, dim=1)
                ).sum(dim=1).mean()
                value_loss = F.mse_loss(values, target_value)
                loss = policy_loss + arguments.value_weight * value_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running_policy += policy_loss.item() * len(boards)
            running_value += value_loss.item() * len(boards)
            seen += len(boards)

        validation_policy, validation_value = evaluate_loader(
            trainable, validation_loader, device, model.feature_set
        )
        validation_score = (
            validation_policy + arguments.value_weight * validation_value
        )
        if validation_score < best_score:
            best_score = validation_score
            best_epoch = epoch
            best_validation = (validation_policy, validation_value)
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"epoch={epoch} train_policy={running_policy / seen:.5f} "
            f"train_value={running_value / seen:.5f} "
            f"val_policy={validation_policy:.5f} val_value={validation_value:.5f} "
            f"val_score={validation_score:.5f}"
        )

    if best_state is None:
        raise RuntimeError("training completed without a validation checkpoint")
    model.load_state_dict(best_state)
    torch.save(
        {
            "model": model.state_dict(),
            "iteration": iteration + 1,
            "seed": arguments.seed,
            "rules_id": RULES_ID,
            "architecture": {
                "channels": model.stem[0].out_channels,
                "blocks": len(model.tower),
                "value_pooling": model.value_pooling,
                "feature_set": model.feature_set,
            },
            "best_epoch": best_epoch,
            "validation_policy": best_validation[0],
            "validation_value": best_validation[1],
            "examples": len(dataset),
            "data": [str(path) for path in paths],
        },
        checkpoint,
    )
    print(
        f"trained examples={len(dataset)} epochs={arguments.epochs} "
        f"best_epoch={best_epoch} best_val_score={best_score:.5f} "
        f"seconds={time.perf_counter() - started:.2f} checkpoint={checkpoint}"
    )
    del training_loader, validation_loader, optimizer, scaler, trainable, model
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_checkpoint(arguments: argparse.Namespace) -> None:
    device = torch.device(f"cuda:{arguments.devices.split(',')[0].strip()}")
    extension = load_tree_extension()
    model = load_model(Path(arguments.checkpoint), device)
    model.eval()
    result = neural_search(
        model,
        extension,
        [],
        arguments.simulations,
        arguments.batch_size,
        device,
        arguments.c_puct,
        0.3,
        0.0,
        np.random.default_rng(arguments.seed),
    )
    print(
        f"neural_mcts simulations={result['completed']} "
        f"immediate={result['immediate_win_nodes']} "
        f"forced_blocks={result['forced_block_nodes']} "
        f"double_threats={result['double_threat_nodes']} "
        f"fork_attacks={result['fork_attack_nodes']} "
        f"fork_defenses={result['fork_defense_nodes']} "
        f"mean_depth={result.get('depth_sum', 0) / max(1, result['completed']):.2f} "
        f"max_depth={result.get('max_depth', 0)}"
    )
    print("move,prior,visits,current_player_value")
    for child in sorted(result["children"], key=lambda item: item["visits"], reverse=True):
        visits = child["visits"]
        black_value = child["value_sum"] / visits if visits else 0.0
        print(
            f"{child['move'][0]}:{child['move'][1]},"
            f"{child['prior']:.6f},{visits},{black_value:.6f}"
        )


def run_route_feature_test() -> None:
    attack_history = [
        (32, 31), (32, 33), (33, 32), (34, 32),
        (32, 30), (31, 33), (34, 33),
    ]
    state, player = state_from_history(attack_history)
    boards = torch.from_numpy(state.board)[None]
    players = torch.tensor((player,), dtype=torch.uint8)
    features = encode_boards(boards, players, FEATURE_ROUTES)
    attack = (33, 33)
    if features[0, 6, attack[0], attack[1]].item() != 1.0:
        raise AssertionError("fork attack is not marked as a current route entry")
    state.play(attack, player)
    after_features = encode_boards(
        torch.from_numpy(state.board)[None], players, FEATURE_ROUTES
    )
    if after_features[0, 4, 32, 33].item() != 0.75:
        raise AssertionError("fork attack did not create a degree-three route node")

    defense_history = [
        (31, 32), (30, 32), (30, 31), (31, 33), (31, 31),
        (29, 32), (30, 30), (28, 32), (32, 33),
    ]
    state, player = state_from_history(defense_history)
    features = encode_boards(
        torch.from_numpy(state.board)[None],
        torch.tensor((player,), dtype=torch.uint8),
        FEATURE_ROUTES,
    )
    defense = (32, 31)
    if features[0, 7, defense[0], defense[1]].item() != 1.0:
        raise AssertionError("fork defense is not marked as an opponent route entry")

    synthetic = torch.zeros((1, SIZE, SIZE), dtype=torch.uint8)
    center = CENTER
    synthetic[0, center, center] = WHITE
    synthetic[0, center - 1, center] = WHITE
    synthetic[0, center + 1, center] = WHITE
    synthetic[0, center, center - 1] = WHITE
    synthetic[0, center, center + 1] = WHITE
    features = encode_boards(
        synthetic,
        torch.tensor((WHITE,), dtype=torch.uint8),
        FEATURE_ROUTES,
    )
    if features[0, 4, center, center].item() != 1.0:
        raise AssertionError("degree-four route node is not encoded as 1.0")
    print(
        "route_feature_test=PASS attack_entry=33,33 "
        "degree_three=32,33 defense_entry=32,31 degree_four=PASS"
    )


def run_tactical_acceptance(arguments: argparse.Namespace) -> None:
    device = torch.device(f"cuda:{arguments.devices.split(',')[0].strip()}")
    torch.cuda.set_device(device)
    extension = load_tree_extension()
    model = load_model(Path(arguments.checkpoint), device)
    model.eval()
    python_rng = random.Random(arguments.seed)
    cases = [
        {
            "name": "immediate-win",
            "history": [
                (32, 31), (33, 32), (31, 31), (34, 32), (33, 31),
                (35, 32), (31, 32), (34, 31), (33, 33),
            ],
            "expected": (34, 33),
        },
        {
            "name": "forced-block",
            "history": [
                (32, 31), (33, 32), (31, 31), (34, 32),
                (33, 31), (35, 32), (31, 32), (34, 31),
            ],
            "expected": (34, 33),
        },
        {
            "name": "fork-attack",
            "history": [
                (32, 31), (32, 33), (33, 32), (34, 32),
                (32, 30), (31, 33), (34, 33),
            ],
            "expected": (33, 33),
            "threats": {(32, 34), (33, 31)},
        },
        {
            "name": "fork-defense",
            "history": [
                (31, 32), (30, 32), (30, 31), (31, 33), (31, 31),
                (29, 32), (30, 30), (28, 32), (32, 33),
            ],
            "expected": (32, 31),
            "expected_moves": {
                (29, 31), (29, 33), (32, 31), (32, 34),
                (33, 32), (33, 33),
            },
            "forks_before": [(32, 31)],
        },
        {
            "name": "indirect-fork-defense",
            "history": [
                (31, 32), (33, 32), (32, 31), (34, 32),
                (34, 33), (33, 33), (33, 31), (35, 33),
                (34, 34), (31, 33), (30, 33), (34, 35),
            ],
            "expected": (35, 34),
            "forks_before": [(33, 34)],
        },
    ]

    for index, case in enumerate(cases):
        history = case["history"]
        state, player = state_from_history(history)
        result = neural_search(
            model,
            extension,
            history,
            arguments.simulations,
            arguments.batch_size,
            device,
            arguments.c_puct,
            0.3,
            0.0,
            np.random.default_rng(arguments.seed + index),
        )
        move = best_search_move(result, state, player, python_rng)
        expected_moves = case.get("expected_moves", {case["expected"]})
        if move not in expected_moves:
            raise AssertionError(
                f"{case['name']}: chose {move}, expected one of {sorted(expected_moves)}"
            )
        detail = ""
        if case["name"] == "immediate-win":
            if move not in immediate_wins(state, player):
                raise AssertionError("selected immediate-win move does not win")
            detail = "ring completed"
        elif case["name"] == "forced-block":
            opponent_threats = immediate_wins(state, other_player(player))
            if opponent_threats != [move]:
                raise AssertionError(
                    f"forced-block threats are {opponent_threats}, expected {[move]}"
                )
            detail = "unique opponent win blocked"
        elif case["name"] == "fork-attack":
            creates_fork, threats = move_creates_fork(state, player, move)
            if not creates_fork or set(threats) != case["threats"]:
                raise AssertionError(
                    f"fork threats are {threats}, expected {sorted(case['threats'])}"
                )
            detail = f"two wins created: {sorted(threats)}"
        else:
            opponent = other_player(player)
            before = forking_moves(state, opponent)
            state.play(move, player)
            after = forking_moves(state, opponent)
            state.undo(move)
            expected_before = case.get("forks_before", [move])
            if before != expected_before or after:
                raise AssertionError(
                    f"fork-defense before={before} after={after}, "
                    f"expected {expected_before} then []"
                )
            detail = f"opponent fork {before} prevented"
        print(
            f"tactical {case['name']}=PASS player={player} move={move} "
            f"{detail}"
        )
    print("tactical_acceptance=PASS cases=5")


def play_logged_game(arguments: argparse.Namespace) -> None:
    checkpoint = Path(arguments.checkpoint)
    if not checkpoint.exists():
        raise RuntimeError(f"checkpoint does not exist: {checkpoint}")
    device = torch.device(f"cuda:{arguments.devices.split(',')[0].strip()}")
    torch.cuda.set_device(device)
    extension = load_tree_extension()
    model = load_model(checkpoint, device)
    model.eval()
    neural_color = BLACK if arguments.neural_color == "black" else WHITE
    state = GameState()
    history: list[tuple[int, int]] = []
    player = BLACK
    winner = 0
    numpy_rng = np.random.default_rng(arguments.seed)
    python_rng = random.Random(arguments.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(arguments.seed)

    print(
        f"game_start neural_color={arguments.neural_color} opponent=rollout "
        f"simulations={arguments.simulations}"
    )
    for ply in range(arguments.max_game_plies):
        own_wins = immediate_wins(state, player)
        opponent_wins = immediate_wins(state, other_player(player))
        if player == neural_color:
            actor = "neural"
            result = neural_search(
                model,
                extension,
                history,
                arguments.simulations,
                arguments.batch_size,
                device,
                arguments.c_puct,
                0.3,
                0.0,
                numpy_rng,
            )
        else:
            actor = "rollout"
            result = rollout_search(
                extension,
                history,
                arguments.simulations,
                arguments.batch_size,
                arguments.rollout_plies,
                device,
                generator,
                arguments.seed + ply * 1009,
            )
        move = best_search_move(result, state, player, python_rng)
        creates_fork, fork_threats = move_creates_fork(state, player, move)
        tactic = "normal"
        if move in own_wins:
            tactic = "win"
        elif len(opponent_wins) == 1 and move == opponent_wins[0]:
            tactic = "block"
        elif creates_fork:
            tactic = "fork:" + "/".join(
                f"{x},{y}" for x, y in sorted(fork_threats)
            )
        elif result.get("fork_defense_nodes", 0):
            tactic = "fork-block"
        state.play(move, player)
        history.append(move)
        color = "black" if player == BLACK else "white"
        print(
            f"ply={ply + 1:02d} player={color} actor={actor} "
            f"move={move[0]},{move[1]} tactic={tactic}"
        )
        result = state.result_after_play(player)
        if result is not None:
            winner = result
            break
        player = other_player(player)

    winner_name = "draw" if winner == 0 else "black" if winner == BLACK else "white"
    neural_won = winner == neural_color
    print(
        f"game_end winner={winner_name} neural_won={str(neural_won).lower()} "
        f"plies={len(history)}"
    )
    print("history=" + ";".join(f"{x},{y}" for x, y in history))


def move_tactical_label(
    state: GameState, player: int, move: tuple[int, int]
) -> str:
    own_wins = immediate_wins(state, player)
    opponent = other_player(player)
    opponent_wins = immediate_wins(state, opponent)
    opponent_forks = forking_moves(state, opponent)
    creates_fork, fork_threats = move_creates_fork(state, player, move)

    state.play(move, player)
    try:
        # v2: only BLACK completing a ring is an immediate win.
        wins = state.has_ring(player) and player == BLACK
        created_threats = [] if wins else immediate_wins(state, player)
        blocks_fork = move in opponent_forks and not forking_moves(state, opponent)
    finally:
        state.undo(move)

    if move in own_wins:
        return "win"
    if len(opponent_wins) == 1 and move == opponent_wins[0]:
        return f"block:{move[0]},{move[1]}"
    if creates_fork:
        targets = "/".join(f"{x},{y}" for x, y in sorted(fork_threats))
        return f"fork:{targets}"
    if blocks_fork:
        return f"fork-block:{move[0]},{move[1]}"
    if len(created_threats) == 1:
        target = created_threats[0]
        return f"threat:{target[0]},{target[1]}"
    return "normal"


def single_threat_moves(
    state: GameState, player: int
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    result: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for move in sorted(state.legal_moves(player)):
        state.play(move, player)
        try:
            if state.has_ring(player):
                continue
            threats = immediate_wins(state, player)
            if len(threats) == 1:
                result.append((move, threats[0]))
        finally:
            state.undo(move)
    return result


def play_interactive_game(arguments: argparse.Namespace) -> None:
    checkpoint = Path(arguments.checkpoint)
    if not checkpoint.exists():
        raise RuntimeError(f"checkpoint does not exist: {checkpoint}")
    device = torch.device(f"cuda:{arguments.devices.split(',')[0].strip()}")
    torch.cuda.set_device(device)
    extension = load_tree_extension()
    model = load_model(checkpoint, device)
    model.eval()
    human_color = BLACK if arguments.human_color == "black" else WHITE
    neural_color = other_player(human_color)
    state = GameState()
    history: list[tuple[int, int]] = []
    player = BLACK
    winner = 0
    numpy_rng = np.random.default_rng(arguments.seed)
    python_rng = random.Random(arguments.seed)
    neural_defenses = 0
    neural_forks = 0
    neural_threats = 0

    print(
        f"interactive_start human_color={arguments.human_color} "
        f"neural_color={'black' if neural_color == BLACK else 'white'} "
        f"simulations={arguments.simulations}"
    )
    for ply in range(arguments.max_game_plies):
        color = "black" if player == BLACK else "white"
        if player == human_color:
            legal = sorted(state.legal_moves(player))
            own_wins = sorted(immediate_wins(state, player))
            must_block = sorted(immediate_wins(state, neural_color))
            forks = sorted(forking_moves(state, player))
            single_threats = single_threat_moves(state, player)
            print(
                f"human_turn ply={ply + 1} legal={legal} wins={own_wins} "
                f"must_block={must_block} forks={forks} "
                f"single_threats={single_threats}"
            )
            while True:
                raw = input("move x,y> ").strip()
                try:
                    x_text, y_text = raw.split(",", 1)
                    move = (int(x_text), int(y_text))
                except ValueError:
                    print("invalid input; use x,y")
                    continue
                if move not in legal:
                    print(f"illegal move {move}")
                    continue
                break
            actor = "human"
        else:
            result = neural_search(
                model,
                extension,
                history,
                arguments.simulations,
                arguments.batch_size,
                device,
                arguments.c_puct,
                0.3,
                0.0,
                numpy_rng,
            )
            move = best_search_move(result, state, player, python_rng)
            actor = "neural"

        tactic = move_tactical_label(state, player, move)
        if player == neural_color:
            neural_defenses += tactic.startswith(("block:", "fork-block:"))
            neural_forks += tactic.startswith("fork:")
            neural_threats += tactic.startswith("threat:")
        state.play(move, player)
        history.append(move)
        print(
            f"ply={ply + 1:02d} player={color} actor={actor} "
            f"move={move[0]},{move[1]} tactic={tactic}"
        )
        result = state.result_after_play(player)
        if result is not None:
            winner = result
            break
        player = other_player(player)

    winner_name = "draw" if winner == 0 else "black" if winner == BLACK else "white"
    neural_won = winner == neural_color
    advanced = neural_forks > 0
    accepted = neural_won and neural_defenses > 0 and advanced
    print(
        f"interactive_end winner={winner_name} neural_won={str(neural_won).lower()} "
        f"neural_defenses={neural_defenses} neural_threats={neural_threats} "
        f"neural_forks={neural_forks} advanced_acceptance={str(accepted).lower()} "
        f"plies={len(history)}"
    )
    print("history=" + ";".join(f"{x},{y}" for x, y in history))
    if arguments.require_advanced and not accepted:
        raise RuntimeError(
            "interactive acceptance requires a neural win, a defensive move, "
            "and a fork"
        )


def run_advanced_game_test() -> None:
    history = [
        (31, 32), (33, 32), (30, 32), (33, 33),
        (31, 31), (31, 33), (29, 32), (34, 33),
        (30, 31), (30, 33), (29, 31), (30, 30),
        (28, 31), (29, 30), (28, 32), (29, 33),
        (27, 31), (28, 30), (27, 32), (28, 33),
        (35, 33), (32, 33), (32, 34), (33, 34),
    ]
    expected = {
        9: "threat:30,33",
        10: "block:30,33",
        11: "threat:30,30",
        12: "block:30,30",
        13: "threat:29,30",
        14: "block:29,30",
        15: "threat:29,33",
        16: "block:29,33",
        17: "threat:28,30",
        18: "block:28,30",
        19: "threat:28,33",
        20: "block:28,33",
        22: "fork:32,34/33,34",
        24: "win",
    }
    state = GameState()
    player = BLACK
    neural_defenses = 0
    neural_forks = 0
    for ply, move in enumerate(history, 1):
        if not state.is_legal(move, player):
            raise AssertionError(f"advanced game ply {ply} is illegal: {move}")
        tactic = move_tactical_label(state, player, move)
        if ply in expected and tactic != expected[ply]:
            raise AssertionError(
                f"advanced game ply {ply}: tactic={tactic}, expected={expected[ply]}"
            )
        if player == WHITE:
            neural_defenses += tactic.startswith("block:")
            neural_forks += tactic.startswith("fork:")
        state.play(move, player)
        won = state.has_ring(player)
        if won != (ply == len(history)):
            raise AssertionError(
                f"advanced game unexpected terminal state at ply {ply}: won={won}"
            )
        player = other_player(player)
    if neural_defenses != 6 or neural_forks != 1:
        raise AssertionError(
            f"advanced game defenses={neural_defenses} forks={neural_forks}"
        )
    print(
        "advanced_game_test=PASS neural_color=white defenses=6 "
        "fork=32,34/33,34 win=33,34 plies=24"
    )


def run_search_safety_test(arguments: argparse.Namespace) -> None:
    selection_state = GameState()
    selection_result = {
        "completed": 10_000,
        "children": [
            {"move": (31, 32), "visits": 2_000, "value_sum": -1_990.0},
            {"move": (33, 32), "visits": 400, "value_sum": -200.0},
            {"move": (32, 31), "visits": 1, "value_sum": 1.0},
        ],
    }
    selected = best_search_move(
        selection_result, selection_state, BLACK, random.Random(arguments.seed)
    )
    if selected != (33, 32):
        raise AssertionError(
            f"value-aware root selection chose {selected}, expected {(33, 32)}"
        )
    print(
        "search_safety_test=value-aware-selection PASS "
        "rejected=most-visited/underexplored"
    )

    device = torch.device(f"cuda:{arguments.devices.split(',')[0].strip()}")
    torch.cuda.set_device(device)
    extension = load_tree_extension()
    model = load_model(Path(arguments.checkpoint), device)
    model.eval()
    cases = [
        {
            "name": "one-ply",
            "history": [
                (32, 33), (31, 32), (33, 32), (30, 32), (34, 32),
                (30, 33), (34, 33), (34, 31), (35, 32),
            ],
            "player": WHITE,
        },
        {
            "name": "indirect-fork-defense",
            "history": [
                (31, 32), (33, 32), (32, 31), (34, 32),
                (34, 33), (33, 33), (33, 31), (35, 33),
                (34, 34), (31, 33), (30, 33), (34, 35),
            ],
            "player": BLACK,
            "expected": (35, 34),
        },
        {
            "name": "forcing-chain-defense",
            "history": [
                (33, 32), (32, 31), (33, 31), (33, 30), (31, 32),
                (30, 32), (34, 32), (34, 30), (32, 33), (30, 31),
            ],
            "player": BLACK,
            "expected_moves": {(30, 33), (31, 31), (31, 33), (32, 30)},
        },
        {
            "name": "new-landing-chain-safety",
            "history": [
                (31, 32), (33, 32), (32, 31), (34, 32), (34, 33),
                (33, 31), (33, 33), (31, 31), (32, 30), (32, 29),
            ],
            "player": BLACK,
            "expected_moves": {
                (30, 31), (30, 32), (31, 29), (31, 30),
                (31, 33), (32, 28), (32, 33), (33, 29),
                (33, 30), (33, 34), (34, 34), (35, 33),
            },
        },
        {
            "name": "late-refutation-selection",
            "history": [
                (33, 32), (31, 32), (34, 32), (31, 33),
                (35, 32), (30, 33), (33, 33),
            ],
            "player": WHITE,
            "expected_selection": (30, 32),
        },
    ]
    for index, case in enumerate(cases):
        history = case["history"]
        state, player = state_from_history(history)
        if player != case["player"]:
            raise AssertionError(
                f"{case['name']} fixture player is {player}, expected {case['player']}"
            )
        result = neural_search(
            model,
            extension,
            history,
            arguments.simulations,
            arguments.batch_size,
            device,
            arguments.c_puct,
            0.3,
            0.0,
            np.random.default_rng(arguments.seed + index),
        )
        children = result["children"]
        if not children:
            raise AssertionError(f"{case['name']} fixture returned no root children")
        if "expected" in case:
            child_moves = [tuple(child["move"]) for child in children]
            if child_moves != [case["expected"]]:
                raise AssertionError(
                    f"{case['name']} retained {child_moves}, expected {[case['expected']]}"
                )
        elif "expected_moves" in case:
            child_moves = {tuple(child["move"]) for child in children}
            if child_moves != case["expected_moves"]:
                raise AssertionError(
                    f"{case['name']} retained {sorted(child_moves)}, "
                    f"expected {sorted(case['expected_moves'])}"
                )
        else:
            suicidal: list[tuple[int, int]] = []
            for child in children:
                move = tuple(child["move"])
                state.play(move, player)
                try:
                    if immediate_wins(state, BLACK):
                        suicidal.append(move)
                finally:
                    state.undo(move)
            if suicidal:
                raise AssertionError(
                    f"{case['name']} retained one-ply losing moves: {suicidal}"
                )
        if "expected_selection" in case:
            selected_move = best_search_move(
                result, state, player, random.Random(arguments.seed + index)
            )
            if selected_move != case["expected_selection"]:
                raise AssertionError(
                    f"{case['name']} selected {selected_move}, "
                    f"expected {case['expected_selection']}"
                )
            best = next(
                child for child in children
                if tuple(child["move"]) == selected_move
            )
        else:
            best = max(children, key=lambda child: child["visits"])
        best_value = (
            best["value_sum"] / best["visits"] if best["visits"] else 0.0
        )
        print(
            f"search_safety_test={case['name']} PASS "
            f"simulations={arguments.simulations} batch_size={arguments.batch_size} "
            f"move={tuple(best['move'])} black_value={best_value:+.6f} "
            f"root_children={len(children)}"
        )


def add_common_self_play(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rollout-plies", type=int, default=64)
    parser.add_argument("--max-game-plies", type=int, default=80)
    parser.add_argument("--temperature-plies", type=int, default=12)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--mode", choices=("rollout", "neural"), default="rollout")
    parser.add_argument("--seed", type=int, default=60782)


def add_training(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--devices", default="0")
    parser.add_argument("--data", nargs="+", default=[str(DEFAULT_DATA_DIR / "*.npz")])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--value-weight", type=float, default=2.0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=60782)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    self_play_parser = subparsers.add_parser("self-play")
    add_common_self_play(self_play_parser)
    train_parser = subparsers.add_parser("train")
    add_training(train_parser)
    migrate_parser = subparsers.add_parser("migrate-route-features")
    migrate_parser.add_argument("--source", required=True)
    migrate_parser.add_argument("--destination", required=True)
    subparsers.add_parser("test-route-features")
    subparsers.add_parser("test-advanced-game")
    safety_parser = subparsers.add_parser("test-search-safety")
    safety_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    safety_parser.add_argument("--devices", default="0")
    safety_parser.add_argument("--simulations", type=int, default=2048)
    safety_parser.add_argument("--batch-size", type=int, default=128)
    safety_parser.add_argument("--c-puct", type=float, default=1.5)
    safety_parser.add_argument("--seed", type=int, default=60782)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    evaluate_parser.add_argument("--devices", default="0,1")
    evaluate_parser.add_argument("--simulations", type=int, default=4096)
    evaluate_parser.add_argument("--batch-size", type=int, default=128)
    evaluate_parser.add_argument("--c-puct", type=float, default=1.5)
    evaluate_parser.add_argument("--seed", type=int, default=60782)
    arena_parser = subparsers.add_parser("arena")
    arena_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    arena_parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    arena_parser.add_argument("--devices", default="0,1")
    arena_parser.add_argument("--games", type=int, default=16)
    arena_parser.add_argument("--simulations", type=int, default=256)
    arena_parser.add_argument("--batch-size", type=int, default=64)
    arena_parser.add_argument("--rollout-plies", type=int, default=64)
    arena_parser.add_argument("--max-game-plies", type=int, default=80)
    arena_parser.add_argument("--c-puct", type=float, default=1.5)
    arena_parser.add_argument("--seed", type=int, default=60782)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    compare_parser.add_argument("--opponent-checkpoint", required=True)
    compare_parser.add_argument("--devices", default="0,1")
    compare_parser.add_argument("--games", type=int, default=16)
    compare_parser.add_argument("--simulations", type=int, default=256)
    compare_parser.add_argument("--batch-size", type=int, default=64)
    compare_parser.add_argument("--max-game-plies", type=int, default=80)
    compare_parser.add_argument("--opening-plies", type=int, default=4)
    compare_parser.add_argument("--c-puct", type=float, default=1.5)
    compare_parser.add_argument("--seed", type=int, default=60782)
    tactics_parser = subparsers.add_parser("tactics")
    tactics_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    tactics_parser.add_argument("--devices", default="0")
    tactics_parser.add_argument("--simulations", type=int, default=32)
    tactics_parser.add_argument("--batch-size", type=int, default=8)
    tactics_parser.add_argument("--c-puct", type=float, default=1.5)
    tactics_parser.add_argument("--seed", type=int, default=60782)
    play_parser = subparsers.add_parser("play")
    play_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    play_parser.add_argument("--devices", default="0")
    play_parser.add_argument("--neural-color", choices=("black", "white"), default="white")
    play_parser.add_argument("--simulations", type=int, default=256)
    play_parser.add_argument("--batch-size", type=int, default=64)
    play_parser.add_argument("--rollout-plies", type=int, default=64)
    play_parser.add_argument("--max-game-plies", type=int, default=80)
    play_parser.add_argument("--c-puct", type=float, default=1.5)
    play_parser.add_argument("--seed", type=int, default=60782)
    interactive_parser = subparsers.add_parser("human-play")
    interactive_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    interactive_parser.add_argument("--devices", default="0")
    interactive_parser.add_argument(
        "--human-color", choices=("black", "white"), default="black"
    )
    interactive_parser.add_argument("--simulations", type=int, default=256)
    interactive_parser.add_argument("--batch-size", type=int, default=64)
    interactive_parser.add_argument("--max-game-plies", type=int, default=80)
    interactive_parser.add_argument("--c-puct", type=float, default=1.5)
    interactive_parser.add_argument("--seed", type=int, default=60782)
    interactive_parser.add_argument("--require-advanced", action="store_true")
    league_parser = subparsers.add_parser("league-train")
    league_parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    league_parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    league_parser.add_argument("--devices", default="0,1")
    league_parser.add_argument("--train-device", default="0")
    league_parser.add_argument("--hours", type=float, default=2.0)
    league_parser.add_argument("--games-per-cycle", type=int, default=512)
    league_parser.add_argument("--simulations", type=int, default=256)
    league_parser.add_argument("--batch-size", type=int, default=896)
    league_parser.add_argument("--max-game-plies", type=int, default=80)
    league_parser.add_argument("--temperature-plies", type=int, default=12)
    league_parser.add_argument("--c-puct", type=float, default=1.5)
    league_parser.add_argument("--epochs", type=int, default=6)
    league_parser.add_argument("--train-batch-size", type=int, default=448)
    league_parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    league_parser.add_argument("--value-weight", type=float, default=2.0)
    league_parser.add_argument("--validation-fraction", type=float, default=0.1)
    league_parser.add_argument("--replay-files", type=int, default=8)
    league_parser.add_argument("--arena-games", type=int, default=64)
    league_parser.add_argument("--arena-simulations", type=int, default=256)
    league_parser.add_argument("--arena-batch-size", type=int, default=128)
    league_parser.add_argument("--opening-plies", type=int, default=4)
    league_parser.add_argument("--seed", type=int, default=60782)
    route_parser = subparsers.add_parser("route-experiment")
    route_parser.add_argument("--baseline-checkpoint", required=True)
    route_parser.add_argument("--output-dir", required=True)
    route_parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    route_parser.add_argument("--devices", default="0,1")
    route_parser.add_argument("--train-device", default="0")
    route_parser.add_argument("--cycles", type=int, default=3)
    route_parser.add_argument("--games-per-cycle", type=int, default=512)
    route_parser.add_argument("--simulations", type=int, default=256)
    route_parser.add_argument("--batch-size", type=int, default=768)
    route_parser.add_argument("--max-game-plies", type=int, default=80)
    route_parser.add_argument("--temperature-plies", type=int, default=12)
    route_parser.add_argument("--c-puct", type=float, default=1.5)
    route_parser.add_argument("--epochs", type=int, default=6)
    route_parser.add_argument("--train-batch-size", type=int, default=448)
    route_parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    route_parser.add_argument("--value-weight", type=float, default=2.0)
    route_parser.add_argument("--validation-fraction", type=float, default=0.1)
    route_parser.add_argument("--replay-files", type=int, default=8)
    route_parser.add_argument("--arena-games", type=int, default=64)
    route_parser.add_argument("--arena-simulations", type=int, default=256)
    route_parser.add_argument("--arena-batch-size", type=int, default=128)
    route_parser.add_argument("--opening-plies", type=int, default=4)
    route_parser.add_argument("--seed", type=int, default=260782)
    cycle_parser = subparsers.add_parser("cycle")
    add_common_self_play(cycle_parser)
    cycle_parser.add_argument("--epochs", type=int, default=8)
    cycle_parser.add_argument("--train-batch-size", type=int, default=128)
    cycle_parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    cycle_parser.add_argument("--value-weight", type=float, default=2.0)
    cycle_parser.add_argument("--validation-fraction", type=float, default=0.1)
    cycle_parser.add_argument("--train-device", default="0")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if arguments.command == "self-play":
        generate_self_play(arguments)
    elif arguments.command == "train":
        train_model(arguments)
    elif arguments.command == "migrate-route-features":
        migrate_route_checkpoint(Path(arguments.source), Path(arguments.destination))
    elif arguments.command == "test-route-features":
        run_route_feature_test()
    elif arguments.command == "test-advanced-game":
        run_advanced_game_test()
    elif arguments.command == "test-search-safety":
        run_search_safety_test(arguments)
    elif arguments.command == "evaluate":
        evaluate_checkpoint(arguments)
    elif arguments.command == "arena":
        run_arena(arguments)
    elif arguments.command == "compare":
        run_model_arena(arguments)
    elif arguments.command == "tactics":
        run_tactical_acceptance(arguments)
    elif arguments.command == "play":
        play_logged_game(arguments)
    elif arguments.command == "human-play":
        play_interactive_game(arguments)
    elif arguments.command == "league-train":
        run_league_training(arguments)
    elif arguments.command == "route-experiment":
        run_route_experiment(arguments)
    elif arguments.command == "cycle":
        data_path = generate_self_play(arguments)
        train_model(arguments, [data_path])
        evaluate_checkpoint(arguments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
