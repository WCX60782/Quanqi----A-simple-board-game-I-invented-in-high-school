#!/usr/bin/env python3
"""Root-parallel MCTS with batched PyTorch rollouts on one or more GPUs."""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import queue
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


SIZE = 65
CENTER = 33
WHITE = 1
BLACK = 2
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
Move = tuple[int, int]
# After WHITE completes a ring the game continues for this many plies
# (4 rounds = both players move four times). During the extension BLACK may
# counter-kill by completing a ring encircling more points than WHITE's.
EXTENSION_PLIES = 8
TREE_EXTENSION_NAME = "quanqi_tree_ext_v1"
# Identifies the game rules this code implements. Checkpoints and self-play
# data record their own rules_id; loading across mismatched rules is refused.
#
# v2 rules (compared with v1):
#   * opening stone is placed at (33, 33) instead of (32, 32)
#   * a move that would create a "plus" of five same-colour stones in a cross
#     shape (centre + four orthogonally adjacent stones) is illegal for both
#     players
#   * when WHITE completes a ring the game does not end immediately: it enters
#     a 5-round (10-ply) extension. During it BLACK may counter-kill by
#     completing a ring encircling MORE points than WHITE's largest ring
#     (equal = draw, fewer or none = WHITE wins); if WHITE forms another ring
#     or BLACK forms several rings the largest score is used. BLACK completing
#     a ring during normal play still wins immediately.
RULES_ID = "v2"


def load_tree_extension(verbose: bool = False):
    # Prefer a pre-built module so the GUI and self-play can run without an
    # MSVC toolchain on PATH (torch's JIT loader requires `cl` on Windows and
    # will otherwise try to recompile on every import). Rebuild it with the
    # bundled build_ext.bat after editing quanqi_mcts.cpp.
    try:
        import importlib

        return importlib.import_module(TREE_EXTENSION_NAME)
    except ImportError:
        pass

    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("quanqi_mcts.cpp")
    return load(
        name=TREE_EXTENSION_NAME,
        sources=[str(source)],
        extra_cflags=["-O3", "-std=c++17", "-DQUANQI_PYTHON"],
        extra_ldflags=["-pthread"],
        with_cuda=False,
        verbose=verbose,
    )


def other_player(player: int) -> int:
    return WHITE if player == BLACK else BLACK


def _shift_torch(mask: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Return a tensor where out[x, y] == mask[x + dx, y + dy] (0 off board)."""
    result = mask if dx == 0 else torch.zeros_like(mask)
    if dx > 0:
        result[:, :-dx, :] = mask[:, dx:, :]
    elif dx < 0:
        result[:, -dx:, :] = mask[:, :dx, :]
    if dy == 0:
        return result
    out = torch.zeros_like(result)
    if dy > 0:
        out[:, :, :-dy] = result[:, :, dy:]
    else:
        out[:, :, -dy:] = result[:, :, :dy]
    return out


def cross_moves(own: torch.Tensor) -> torch.Tensor:
    """Mark every cell where the mover (whose stones are `own`, shape (B, S, S))
    would create a forbidden plus: a stone with its four orthogonally adjacent
    neighbours all of the same colour."""
    center = (
        _shift_torch(own, -1, 0)
        & _shift_torch(own, 1, 0)
        & _shift_torch(own, 0, -1)
        & _shift_torch(own, 0, 1)
    )
    bad = center
    for dx, dy in DIRECTIONS:
        # A plus centred on an own stone at offset (dx, dy): its other three
        # arms (straight through, and both perpendiculars) must already be own.
        bad = bad | (
            _shift_torch(own, dx, dy)
            & _shift_torch(own, 2 * dx, 2 * dy)
            & _shift_torch(own, dx + dy, dy - dx)
            & _shift_torch(own, dx - dy, dy + dx)
        )
    return bad


class GameState:
    def __init__(self) -> None:
        self.board = np.zeros((SIZE, SIZE), dtype=np.uint8)
        self.stones: list[Move] = []
        self.extension_active = False
        self.extension_plies_left = 0
        self.white_ring_score = 0
        self.extension_stack: list[tuple[bool, int, int]] = []
        self.play((CENTER, CENTER), WHITE)

    def copy(self) -> GameState:
        result = GameState.__new__(GameState)
        result.board = self.board.copy()
        result.stones = self.stones.copy()
        result.extension_active = self.extension_active
        result.extension_plies_left = self.extension_plies_left
        result.white_ring_score = self.white_ring_score
        result.extension_stack = self.extension_stack.copy()
        return result

    def play(self, move: Move, color: int) -> None:
        x, y = move
        self.extension_stack.append(
            (self.extension_active, self.extension_plies_left, self.white_ring_score)
        )
        self.board[x, y] = color
        self.stones.append(move)

    def undo(self, move: Move) -> None:
        self.board[move] = 0
        self.stones.pop()
        self.extension_active, self.extension_plies_left, self.white_ring_score = (
            self.extension_stack.pop()
        )

    def creates_cross(self, move: Move, color: int) -> bool:
        x, y = move

        def cell(nx: int, ny: int) -> int:
            if 0 <= nx < SIZE and 0 <= ny < SIZE:
                return self.board[nx, ny]
            return 0

        # A plus centred on the newly placed stone.
        if all(cell(x + dx, y + dy) == color for dx, dy in DIRECTIONS):
            return True
        # A plus centred on an orthogonally adjacent own stone; the new stone
        # is the fourth arm, so the other three arms must already be `color`.
        for dx, dy in DIRECTIONS:
            cx, cy = x + dx, y + dy
            if cell(cx, cy) != color:
                continue
            arms = sum(
                1
                for ddx, ddy in DIRECTIONS
                if (cx + ddx, cy + ddy) != (x, y)
                and cell(cx + ddx, cy + ddy) == color
            )
            if arms == 3:
                return True
        return False

    def is_legal(self, move: Move, color: int) -> bool:
        x, y = move
        if not (0 <= x < SIZE and 0 <= y < SIZE) or self.board[x, y] != 0:
            return False
        if not any(
            0 <= x + dx < SIZE
            and 0 <= y + dy < SIZE
            and self.board[x + dx, y + dy] != 0
            for dx, dy in DIRECTIONS
        ):
            return False
        # A plus of five same-colour stones is forbidden for both players.
        return not self.creates_cross(move, color)

    def legal_moves(self, color: int) -> list[Move]:
        moves: set[Move] = set()
        for x, y in self.stones:
            for dx, dy in DIRECTIONS:
                candidate = (x + dx, y + dy)
                if self.is_legal(candidate, color):
                    moves.add(candidate)
        return list(moves)

    def adjacent_count(self, move: Move, color: int) -> int:
        x, y = move
        return sum(
            0 <= x + dx < SIZE
            and 0 <= y + dy < SIZE
            and self.board[x + dx, y + dy] == color
            for dx, dy in DIRECTIONS
        )

    def has_ring(self, target: int) -> bool:
        min_x = min(move[0] for move in self.stones) - 1
        max_x = max(move[0] for move in self.stones) + 1
        min_y = min(move[1] for move in self.stones) - 1
        max_y = max(move[1] for move in self.stones) + 1
        if min_x < 0 or max_x >= SIZE or min_y < 0 or max_y >= SIZE:
            return self._has_ring_full(target)

        width = max_y - min_y + 1
        height = max_x - min_x + 1
        external = np.zeros((height, width), dtype=np.bool_)
        pending: deque[Move] = deque()

        def add_external(local_x: int, local_y: int) -> None:
            x, y = min_x + local_x, min_y + local_y
            if self.board[x, y] != target and not external[local_x, local_y]:
                external[local_x, local_y] = True
                pending.append((local_x, local_y))

        for local_x in range(height):
            add_external(local_x, 0)
            add_external(local_x, width - 1)
        for local_y in range(width):
            add_external(0, local_y)
            add_external(height - 1, local_y)
        while pending:
            local_x, local_y = pending.popleft()
            for dx, dy in DIRECTIONS:
                nx, ny = local_x + dx, local_y + dy
                if (
                    0 <= nx < height
                    and 0 <= ny < width
                    and self.board[min_x + nx, min_y + ny] != target
                    and not external[nx, ny]
                ):
                    external[nx, ny] = True
                    pending.append((nx, ny))

        for local_x in range(1, height - 1):
            for local_y in range(1, width - 1):
                x, y = min_x + local_x, min_y + local_y
                if self.board[x, y] != target:
                    if not external[local_x, local_y]:
                        return True
                    continue
                if not any(
                    external[local_x + dx, local_y + dy] for dx, dy in DIRECTIONS
                ):
                    return True
        return False

    def _has_ring_full(self, target: int) -> bool:
        external = np.zeros((SIZE, SIZE), dtype=np.bool_)
        pending: deque[Move] = deque()

        def add_external(x: int, y: int) -> None:
            if self.board[x, y] != target and not external[x, y]:
                external[x, y] = True
                pending.append((x, y))

        for coordinate in range(SIZE):
            add_external(coordinate, 0)
            add_external(coordinate, SIZE - 1)
            add_external(0, coordinate)
            add_external(SIZE - 1, coordinate)
        while pending:
            x, y = pending.popleft()
            for dx, dy in DIRECTIONS:
                nx, ny = x + dx, y + dy
                if (
                    0 <= nx < SIZE
                    and 0 <= ny < SIZE
                    and self.board[nx, ny] != target
                    and not external[nx, ny]
                ):
                    external[nx, ny] = True
                    pending.append((nx, ny))

        visited = np.zeros((SIZE, SIZE), dtype=np.bool_)
        for start_x in range(SIZE):
            for start_y in range(SIZE):
                if external[start_x, start_y] or visited[start_x, start_y]:
                    continue
                component: list[Move] = []
                touches_border = False
                pending.append((start_x, start_y))
                visited[start_x, start_y] = True
                while pending:
                    x, y = pending.popleft()
                    component.append((x, y))
                    if x in (0, SIZE - 1) or y in (0, SIZE - 1):
                        touches_border = True
                    for dx, dy in DIRECTIONS:
                        nx, ny = x + dx, y + dy
                        if (
                            0 <= nx < SIZE
                            and 0 <= ny < SIZE
                            and not external[nx, ny]
                            and not visited[nx, ny]
                        ):
                            visited[nx, ny] = True
                            pending.append((nx, ny))
                if touches_border:
                    continue
                boundary = 0
                for x, y in component:
                    if self.board[x, y] != target:
                        continue
                    if any(
                        0 <= x + dx < SIZE
                        and 0 <= y + dy < SIZE
                        and external[x + dx, y + dy]
                        for dx, dy in DIRECTIONS
                    ):
                        boundary += 1
                if boundary and len(component) > boundary:
                    return True
        return False

    def ring_score(self, target: int) -> int:
        """Largest number of encircled non-target points among `target`'s rings."""
        if not self.has_ring(target):
            return 0
        # Flood the outside from the border through non-target cells.
        external = np.zeros((SIZE, SIZE), dtype=np.bool_)
        pending: deque[Move] = deque()

        def add_external(x: int, y: int) -> None:
            if self.board[x, y] != target and not external[x, y]:
                external[x, y] = True
                pending.append((x, y))

        for coordinate in range(SIZE):
            add_external(coordinate, 0)
            add_external(coordinate, SIZE - 1)
            add_external(0, coordinate)
            add_external(SIZE - 1, coordinate)
        while pending:
            x, y = pending.popleft()
            for dx, dy in DIRECTIONS:
                nx, ny = x + dx, y + dy
                if (
                    0 <= nx < SIZE
                    and 0 <= ny < SIZE
                    and self.board[nx, ny] != target
                    and not external[nx, ny]
                ):
                    external[nx, ny] = True
                    pending.append((nx, ny))

        enclosed = (~external) & (self.board != target)
        visited = np.zeros((SIZE, SIZE), dtype=np.bool_)
        best = 0
        for start_x in range(SIZE):
            for start_y in range(SIZE):
                if not enclosed[start_x, start_y] or visited[start_x, start_y]:
                    continue
                count = 0
                pending.append((start_x, start_y))
                visited[start_x, start_y] = True
                while pending:
                    x, y = pending.popleft()
                    count += 1
                    for dx, dy in DIRECTIONS:
                        nx, ny = x + dx, y + dy
                        if (
                            0 <= nx < SIZE
                            and 0 <= ny < SIZE
                            and enclosed[nx, ny]
                            and not visited[nx, ny]
                        ):
                            visited[nx, ny] = True
                            pending.append((nx, ny))
                best = max(best, count)
        return best

    def result_after_play(self, color: int) -> int | None:
        """Resolve the game after `color` just placed a stone.

        Returns None (keep playing), WHITE, BLACK, or 0 (draw). Calling this
        advances the extension-phase state, so it is only used in forward game
        play (GUI / self-play / arena), never during search.
        """
        if self.extension_active:
            self.extension_plies_left -= 1
            if color == WHITE and self.has_ring(WHITE):
                self.white_ring_score = max(
                    self.white_ring_score, self.ring_score(WHITE)
                )
            if color == BLACK and self.has_ring(BLACK):
                black_score = self.ring_score(BLACK)
                if black_score > self.white_ring_score:
                    return BLACK
                if black_score == self.white_ring_score:
                    return 0
                return WHITE
            if self.extension_plies_left <= 0:
                return WHITE  # black never counter-killed -> 判黑负
            return None

        # Normal play: BLACK completing a ring wins immediately; WHITE
        # completing a ring opens the 5-round (10-ply) extension.
        if color == BLACK and self.has_ring(BLACK):
            return BLACK
        if color == WHITE and self.has_ring(WHITE):
            self.extension_active = True
            self.extension_plies_left = EXTENSION_PLIES
            self.white_ring_score = self.ring_score(WHITE)
            return None
        return None


@dataclass
class WorkerConfig:
    device: str
    simulations: int
    batch_size: int
    rollout_plies: int
    exploration: float
    virtual_loss: float
    seed: int
    initial_moves: list[Move]
    root_symmetry: bool

@dataclass
class WorkerStats:
    completed: int = 0
    black_wins: int = 0
    white_wins: int = 0
    draws: int = 0
    immediate_win_nodes: int = 0
    forced_block_nodes: int = 0
    double_threat_nodes: int = 0
    fork_attack_nodes: int = 0
    fork_defense_nodes: int = 0

def neighbor_count(mask: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(mask, dtype=torch.int16)
    result[:, 1:, :] += mask[:, :-1, :]
    result[:, :-1, :] += mask[:, 1:, :]
    result[:, :, 1:] += mask[:, :, :-1]
    result[:, :, :-1] += mask[:, :, 1:]
    return result


def gpu_has_ring(boards: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    target = boards == targets[:, None, None]
    passable = ~target
    external = torch.zeros_like(passable)
    external[:, 0, :] = passable[:, 0, :]
    external[:, -1, :] = passable[:, -1, :]
    external[:, :, 0] = passable[:, :, 0]
    external[:, :, -1] = passable[:, :, -1]

    for iteration in range(SIZE * 2):
        neighbors = neighbor_count(external) > 0
        updated = external | (passable & neighbors)
        if iteration % 8 == 7 and not bool(torch.any(updated ^ external)):
            external = updated
            break
        external = updated

    enclosed_non_target = torch.any(passable & ~external, dim=(1, 2))
    boundary_target = target & (neighbor_count(external) > 0)
    internal_target = torch.any(target & ~boundary_target, dim=(1, 2))
    return enclosed_non_target | internal_target


def gpu_enclosed_count(boards: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Number of points encircled by `targets`' rings (sum over all rings)."""
    target = boards == targets[:, None, None]
    passable = ~target
    external = torch.zeros_like(passable)
    external[:, 0, :] = passable[:, 0, :]
    external[:, -1, :] = passable[:, -1, :]
    external[:, :, 0] = passable[:, :, 0]
    external[:, :, -1] = passable[:, :, -1]

    for iteration in range(SIZE * 2):
        neighbors = neighbor_count(external) > 0
        updated = external | (passable & neighbors)
        if iteration % 8 == 7 and not bool(torch.any(updated ^ external)):
            external = updated
            break
        external = updated
    return (passable & ~external).sum(dim=(1, 2))


@torch.inference_mode()
def gpu_rollouts(
    board_array: np.ndarray,
    player_array: np.ndarray,
    device: torch.device,
    rollout_plies: int,
    generator: torch.Generator,
) -> list[int]:
    boards = torch.as_tensor(
        board_array, device=device, dtype=torch.uint8
    ).clone()
    players = torch.as_tensor(player_array, device=device, dtype=torch.uint8).clone()
    active = torch.ones(len(board_array), device=device, dtype=torch.bool)
    winners = torch.zeros(len(board_array), device=device, dtype=torch.uint8)
    rows = torch.arange(len(board_array), device=device)
    ext_active = torch.zeros(len(board_array), device=device, dtype=torch.bool)
    ext_plies = torch.zeros(len(board_array), device=device, dtype=torch.long)
    white_score = torch.zeros(len(board_array), device=device, dtype=torch.long)
    all_white = torch.full_like(players, WHITE)
    all_black = torch.full_like(players, BLACK)

    for _ in range(rollout_plies):
        occupied = boards != 0
        own = boards == players[:, None, None]
        geometric = ~occupied & (neighbor_count(occupied) > 0)
        # A plus of five same-colour stones is forbidden for both players.
        legal = geometric & ~cross_moves(own)
        has_legal = torch.any(legal, dim=(1, 2))
        active &= has_legal
        if not bool(torch.any(active)):
            break

        opponent = boards == (3 - players)[:, None, None]
        weights = (
            1.0
            + 4.0 * neighbor_count(own).to(torch.float32).square()
            + 2.0 * neighbor_count(opponent).to(torch.float32)
        )
        weights *= legal
        weights *= active[:, None, None]
        inactive = ~active
        if bool(torch.any(inactive)):
            weights[inactive, 0, 0] = 1.0
        selected = torch.multinomial(
            weights.flatten(1), 1, replacement=True, generator=generator
        ).squeeze(1)
        x = selected // SIZE
        y = selected % SIZE
        boards[rows[active], x[active], y[active]] = players[active]

        # --- v2 rule resolution for the just-played move ---
        white_ring = (
            gpu_has_ring(boards, all_white)
            & (players == WHITE)
            & active
        )
        black_ring = (
            gpu_has_ring(boards, all_black)
            & (players == BLACK)
            & active
        )

        ext_plies = torch.where(ext_active, ext_plies - 1, ext_plies)
        # WHITE forming a ring (normal phase or during extension) raises its
        # score to the largest ring currently on the board.
        white_score = torch.where(
            white_ring,
            torch.maximum(
                white_score,
                gpu_enclosed_count(boards, all_white),
            ),
            white_score,
        )
        newly_extended = white_ring & ~ext_active
        ext_active = ext_active | newly_extended
        ext_plies = torch.where(
            newly_extended,
            torch.full_like(ext_plies, EXTENSION_PLIES),
            ext_plies,
        )

        # BLACK completing a ring resolves the game immediately: bigger than
        # WHITE's score -> black wins; equal -> draw; smaller -> white wins.
        if bool(torch.any(black_ring)):
            black_score = gpu_enclosed_count(boards, all_black)
            winners[black_ring & (black_score > white_score)] = BLACK
            winners[black_ring & (black_score == white_score)] = 0
            winners[black_ring & (black_score < white_score)] = WHITE
        # Extension exhausted without a BLACK ring -> 判黑负 (WHITE wins).
        exhausted = ext_active & ~black_ring & (ext_plies <= 0)
        winners[exhausted] = WHITE

        active &= ~(black_ring | exhausted)
        players[active] = 3 - players[active]

    return winners.cpu().tolist()


def worker(config: WorkerConfig, output: mp.Queue) -> None:
    torch.cuda.set_device(config.device)
    device = torch.device(config.device)
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)
    extension = load_tree_extension()
    tree = extension.GpuTree(
        config.initial_moves,
        config.exploration,
        config.virtual_loss,
        config.seed,
        config.root_symmetry,
    )
    started = time.perf_counter()

    while tree.completed() < config.simulations:
        target_batch = min(config.batch_size, config.simulations - tree.completed())
        boards, players = tree.select_batch(target_batch)
        if len(boards):
            winners = gpu_rollouts(
                boards, players, device, config.rollout_plies, generator
            )
            tree.backup_batch(winners)

    result = dict(tree.results())
    output.put(
        {
            "device": config.device,
            "seconds": time.perf_counter() - started,
            "stats": {key: result[key] for key in WorkerStats().__dict__},
            "children": result["children"],
        }
    )


def parse_moves(value: str) -> list[Move]:
    if not value:
        return []
    result: list[Move] = []
    for token in value.split(";"):
        x, y = token.split(",", maxsplit=1)
        result.append((int(x), int(y)))
    return result


def self_test(devices: list[str]) -> None:
    # Ring fixtures are expressed around the opening stone at (CENTER, CENTER).
    white_state = GameState()
    white_moves = [
        ((34, 33), BLACK),
        ((35, 33), WHITE),
        ((33, 32), BLACK),
        ((34, 32), WHITE),
        ((32, 33), BLACK),
        ((34, 34), WHITE),
    ]
    for index, (move, color) in enumerate(white_moves):
        white_state.play(move, color)
        assert white_state.has_ring(WHITE) == (index == len(white_moves) - 1)

    black_state = GameState()
    black_moves = [
        ((34, 33), BLACK),
        ((35, 33), WHITE),
        ((36, 33), BLACK),
        ((32, 33), WHITE),
        ((35, 32), BLACK),
        ((31, 33), WHITE),
        ((35, 34), BLACK),
    ]
    for index, (move, color) in enumerate(black_moves):
        black_state.play(move, color)
        assert black_state.has_ring(BLACK) == (index == len(black_moves) - 1)

    # Cross (plus) rule: a move that would make five same-colour stones into a
    # cross (centre + four orthogonally adjacent stones) is illegal.
    plus = GameState()                       # opening WHITE at (33, 33)
    plus.play((34, 34), WHITE)               # plus centre
    plus.play((34, 33), WHITE)               # left arm
    plus.play((33, 34), WHITE)               # top arm
    plus.play((35, 34), WHITE)               # bottom arm
    # The right arm (34, 35) would complete the plus: illegal for WHITE,
    # but still a legal geometric move for BLACK.
    assert not plus.is_legal((34, 35), WHITE)
    assert plus.is_legal((34, 35), BLACK)
    assert plus.creates_cross((34, 35), WHITE)
    assert not plus.creates_cross((34, 35), BLACK)

    # Placing the centre stone last is equally forbidden.
    arms = GameState()
    arms.play((34, 33), WHITE)
    arms.play((33, 34), WHITE)
    arms.play((35, 34), WHITE)
    arms.play((34, 35), WHITE)
    assert not arms.is_legal((34, 34), WHITE)
    assert (34, 34) not in arms.legal_moves(WHITE)
    # The cross restriction applies to BLACK as well.
    black_plus = GameState()
    black_plus.play((34, 34), BLACK)
    black_plus.play((34, 33), BLACK)
    black_plus.play((33, 34), BLACK)
    black_plus.play((35, 34), BLACK)
    assert black_plus.creates_cross((34, 35), BLACK)
    assert not black_plus.is_legal((34, 35), BLACK)
    assert (34, 35) not in black_plus.legal_moves(BLACK)

    # v2 extension: WHITE completing a ring continues the game for 5 rounds
    # (10 plies); BLACK may counter-kill with a larger ring.
    extension = GameState()                     # opening WHITE at (33, 33)
    extension.play((34, 33), BLACK)             # diamond centre
    extension.play((35, 33), WHITE)             # diamond corner
    extension.play((33, 32), BLACK)
    extension.play((34, 32), WHITE)             # diamond corner
    extension.play((32, 33), BLACK)
    extension.play((34, 34), WHITE)             # closes WHITE's ring
    assert extension.has_ring(WHITE)
    assert extension.ring_score(WHITE) == 1
    assert extension.result_after_play(WHITE) is None
    assert extension.extension_active
    assert extension.extension_plies_left == EXTENSION_PLIES
    assert extension.white_ring_score == 1
    # Black completes a bigger ring (two encircled points) -> counter-kill.
    for move in [(30, 30), (31, 29), (32, 29), (33, 30), (32, 31)]:
        extension.play(move, BLACK)
    assert not extension.has_ring(BLACK)
    extension.play((31, 31), BLACK)             # closes BLACK's ring
    assert extension.ring_score(BLACK) == 2
    assert extension.result_after_play(BLACK) == BLACK

    # Equal ring scores -> draw.
    drawn = GameState()
    for move, color in [
        ((34, 33), BLACK), ((35, 33), WHITE), ((33, 32), BLACK),
        ((34, 32), WHITE), ((32, 33), BLACK), ((34, 34), WHITE),
    ]:
        drawn.play(move, color)
    assert drawn.result_after_play(WHITE) is None
    for move in [(35, 36), (37, 36), (36, 35)]:
        drawn.play(move, BLACK)
    drawn.play((36, 37), BLACK)                 # score-1 ring around (36,36)
    assert drawn.ring_score(BLACK) == 1
    assert drawn.result_after_play(BLACK) == 0

    # Extension exhausted without a BLACK ring -> 判黑负 (WHITE wins).
    exhausted = GameState()
    for move, color in [
        ((34, 33), BLACK), ((35, 33), WHITE), ((33, 32), BLACK),
        ((34, 32), WHITE), ((32, 33), BLACK), ((34, 34), WHITE),
    ]:
        exhausted.play(move, color)
    assert exhausted.result_after_play(WHITE) is None
    result = None
    for _ in range(EXTENSION_PLIES):
        result = exhausted.result_after_play(BLACK)
    assert result == WHITE

    # BLACK completing a ring during normal play still wins immediately.
    black_win = GameState()
    black_win.play((34, 33), BLACK)
    black_win.play((35, 33), WHITE)
    black_win.play((36, 33), BLACK)
    black_win.play((32, 33), WHITE)
    black_win.play((35, 32), BLACK)
    black_win.play((31, 33), WHITE)
    black_win.play((35, 34), BLACK)             # closes BLACK's ring
    assert black_win.has_ring(BLACK)
    assert black_win.result_after_play(BLACK) == BLACK

    # The vectorised cross detection must agree with the scalar per-state check.
    cross_boards = np.stack(
        [plus.board, arms.board, white_state.board, black_state.board]
    )
    cross_tensor = torch.as_tensor(cross_boards, dtype=torch.uint8)
    for color in (WHITE, BLACK):
        bad = cross_moves(cross_tensor == color)
        for batch in range(len(cross_boards)):
            probe = GameState()
            probe.board = cross_boards[batch].copy()
            for x in range(SIZE):
                for y in range(SIZE):
                    if cross_boards[batch, x, y] != 0:
                        continue
                    assert bool(bad[batch, x, y]) == probe.creates_cross(
                        (x, y), color
                    ), (batch, color, x, y)

    rng = random.Random(60782)
    for _ in range(8):
        state = GameState()
        player = BLACK
        for _ in range(20):
            legal = state.legal_moves(player)
            state.play(rng.choice(legal), player)
            player = other_player(player)
        assert state.has_ring(WHITE) == state._has_ring_full(WHITE)
        assert state.has_ring(BLACK) == state._has_ring_full(BLACK)

    for device_name in devices:
        device = torch.device(device_name)
        boards = torch.as_tensor(
            np.stack([white_state.board, black_state.board]),
            device=device,
            dtype=torch.uint8,
        )
        targets = torch.tensor([WHITE, BLACK], device=device, dtype=torch.uint8)
        assert gpu_has_ring(boards, targets).cpu().tolist() == [True, True]

    extension = load_tree_extension()
    tree = extension.GpuTree([], math.sqrt(2.0), 1.0, 60782, True)
    boards, _ = tree.select_batch(8)
    tree.backup_batch([0] * len(boards))
    assert tree.completed() == 8
    print("self-test: ok")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=16384)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rollout-plies", type=int, default=48)
    parser.add_argument("--exploration", type=float, default=math.sqrt(2.0))
    parser.add_argument("--virtual-loss", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=60782)
    parser.add_argument("--moves", type=parse_moves, default=[])
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--no-root-symmetry", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    devices = [f"cuda:{token.strip()}" for token in arguments.devices.split(",")]
    if arguments.self_test:
        self_test(devices)
        return 0
    if arguments.simulations <= 0 or arguments.batch_size <= 0 or arguments.rollout_plies <= 0:
        raise ValueError("simulation, batch, and rollout values must be positive")

    load_tree_extension(verbose=False)

    context = mp.get_context("spawn")
    output: mp.Queue = context.Queue()
    base = arguments.simulations // len(devices)
    remainder = arguments.simulations % len(devices)
    processes: list[mp.Process] = []
    started = time.perf_counter()
    for index, device in enumerate(devices):
        config = WorkerConfig(
            device=device,
            simulations=base + (1 if index < remainder else 0),
            batch_size=arguments.batch_size,
            rollout_plies=arguments.rollout_plies,
            exploration=arguments.exploration,
            virtual_loss=arguments.virtual_loss,
            seed=arguments.seed + index * 1_000_003,
            initial_moves=arguments.moves,
            root_symmetry=not arguments.no_root_symmetry,
        )
        process = context.Process(target=worker, args=(config, output))
        process.start()
        processes.append(process)

    results = []
    for _ in processes:
        try:
            results.append(output.get(timeout=3600))
        except queue.Empty as error:
            raise RuntimeError("GPU MCTS worker timed out") from error
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"GPU MCTS worker exited with {process.exitcode}")

    merged_stats = {key: 0 for key in WorkerStats().__dict__}
    merged_children: dict[Move, dict[str, float]] = {}
    for result in results:
        for key, value in result["stats"].items():
            merged_stats[key] += value
        for child in result["children"]:
            move = tuple(child["move"])
            merged = merged_children.setdefault(move, {"visits": 0, "value_sum": 0.0})
            merged["visits"] += child["visits"]
            merged["value_sum"] += child["value_sum"]

    seconds = time.perf_counter() - started
    print(
        f"simulations={merged_stats['completed']} devices={','.join(devices)} "
        f"seconds={seconds:.3f} simulations_per_second="
        f"{merged_stats['completed'] / seconds:.3f}"
    )
    print(
        f"black_rollout_wins={merged_stats['black_wins']} "
        f"white_rollout_wins={merged_stats['white_wins']} draws={merged_stats['draws']}"
    )
    print(
        f"pruned_immediate_win_nodes={merged_stats['immediate_win_nodes']} "
        f"pruned_forced_block_nodes={merged_stats['forced_block_nodes']} "
        f"pruned_double_threat_nodes={merged_stats['double_threat_nodes']} "
        f"root_fork_attack_nodes={merged_stats['fork_attack_nodes']} "
        f"root_fork_defense_nodes={merged_stats['fork_defense_nodes']}"
    )
    print("move,visits,black_value")
    for move, child in sorted(
        merged_children.items(), key=lambda item: item[1]["visits"], reverse=True
    ):
        value = child["value_sum"] / child["visits"] if child["visits"] else 0.0
        print(f"{move[0]}:{move[1]},{child['visits']},{value:.6f}")
    for result in results:
        print(f"worker_device={result['device']} worker_seconds={result['seconds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
