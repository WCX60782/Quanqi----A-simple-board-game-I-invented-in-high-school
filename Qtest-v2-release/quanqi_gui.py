#!/usr/bin/env python3
"""Desktop GUI for playing Quanqi against the trained PUCT agent."""

from __future__ import annotations

import argparse
import queue
import random
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
import torch

from quanqi_mcts_gpu import (
    BLACK,
    CENTER,
    EXTENSION_PLIES,
    SIZE,
    WHITE,
    GameState,
    load_tree_extension,
)
from quanqi_zero import (
    DEFAULT_CHECKPOINT,
    fallback_move,
    load_model,
    neural_search,
    visit_policy,
)


BOARD_COLOR = "#c99a5c"
GRID_COLOR = "#272722"
PANEL_COLOR = "#202321"
PANEL_TEXT = "#f2f1eb"
MUTED_TEXT = "#a8ada8"
ACCENT = "#d74c3f"
HOVER = "#2b7a78"


def color_name(color: int) -> str:
    return "白方" if color == WHITE else "黑方"


class QuanqiGui:
    def __init__(
        self,
        root: tk.Tk,
        checkpoint: Path,
        device_name: str,
        simulations: int,
        smoke_test: bool = False,
        screenshot: Path | None = None,
    ) -> None:
        self.root = root
        self.root.title("圈棋 / Quanqi")
        self.root.configure(bg=PANEL_COLOR)
        self.root.resizable(False, False)
        self.device = torch.device(device_name)
        torch.cuda.set_device(self.device)
        self.extension = load_tree_extension()
        self.model = load_model(checkpoint, self.device)
        self.model.eval()
        self.checkpoint = checkpoint
        self.state = GameState()
        self.history: list[tuple[int, int]] = []
        self.current_player = BLACK
        self.human_color = BLACK
        self.self_play_mode = False  # player controls BOTH sides manually
        self.game_over = False
        self.thinking = False
        self.last_move: tuple[int, int] | None = None
        self.view_mode = "full"  # "full" (65x65) | "zoom" (19x19 window)
        self.view_center = [float(CENTER), float(CENTER)]
        self._drag_start: tuple[int, int] | None = None
        self._drag_distance = 0
        self.search_token = 0
        self.result_queue: queue.Queue = queue.Queue()
        self.random = random.Random(60782)
        self.numpy_random = np.random.default_rng(60782)
        self.smoke_test = smoke_test
        self.screenshot = screenshot
        self.smoke_started = time.monotonic()

        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        width_cell = max(7, (screen_width - 310) // (SIZE - 1))
        height_cell = max(7, (screen_height - 110) // (SIZE - 1))
        self.cell = min(12, width_cell, height_cell)
        self.padding = max(8, self.cell)
        self.board_pixels = (SIZE - 1) * self.cell + self.padding * 2

        self.human_color_var = tk.StringVar(value="black")
        self.simulations_var = tk.StringVar(value=str(simulations))
        self.status_var = tk.StringVar()
        self.detail_var = tk.StringVar()
        self._build_ui()
        self.new_game()
        self.root.after(80, self._poll_ai)
        if self.smoke_test:
            self.root.after(200, lambda: self.play_human((CENTER + 1, CENTER)))
            self.root.after(250, self._poll_smoke_test)

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg=PANEL_COLOR)
        container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            container,
            width=self.board_pixels,
            height=self.board_pixels,
            bg=BOARD_COLOR,
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", lambda _event: self.canvas.delete("hover"))
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)

        panel = tk.Frame(container, width=260, bg=PANEL_COLOR, padx=22, pady=22)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)

        tk.Label(
            panel,
            text="圈棋",
            bg=PANEL_COLOR,
            fg=PANEL_TEXT,
            font=("Sans", 25, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            panel,
            text="QUANQI  /  65×65",
            bg=PANEL_COLOR,
            fg=MUTED_TEXT,
            font=("Sans", 9),
            anchor="w",
        ).pack(fill="x", pady=(2, 26))

        tk.Label(
            panel,
            textvariable=self.status_var,
            bg=PANEL_COLOR,
            fg=PANEL_TEXT,
            font=("Sans", 14, "bold"),
            justify="left",
            anchor="w",
            wraplength=210,
        ).pack(fill="x")
        tk.Label(
            panel,
            textvariable=self.detail_var,
            bg=PANEL_COLOR,
            fg=MUTED_TEXT,
            font=("Sans", 10),
            justify="left",
            anchor="w",
            wraplength=210,
        ).pack(fill="x", pady=(7, 24))

        separator = tk.Frame(panel, height=1, bg="#454945")
        separator.pack(fill="x", pady=(0, 20))

        tk.Label(
            panel,
            text="执子",
            bg=PANEL_COLOR,
            fg=MUTED_TEXT,
            font=("Sans", 9, "bold"),
            anchor="w",
        ).pack(fill="x")
        color_row = tk.Frame(panel, bg=PANEL_COLOR)
        color_row.pack(fill="x", pady=(8, 20))
        self.black_radio = tk.Radiobutton(
            color_row,
            text="黑方",
            variable=self.human_color_var,
            value="black",
            command=self.new_game,
            indicatoron=False,
            selectcolor="#414641",
            bg="#2d312e",
            fg=PANEL_TEXT,
            activebackground="#414641",
            activeforeground=PANEL_TEXT,
            relief="flat",
            bd=0,
            font=("Sans", 10, "bold"),
            padx=16,
            pady=8,
        )
        self.black_radio.pack(side="left", fill="x", expand=True)
        self.white_radio = tk.Radiobutton(
            color_row,
            text="白方",
            variable=self.human_color_var,
            value="white",
            command=self.new_game,
            indicatoron=False,
            selectcolor="#414641",
            bg="#2d312e",
            fg=PANEL_TEXT,
            activebackground="#414641",
            activeforeground=PANEL_TEXT,
            relief="flat",
            bd=0,
            font=("Sans", 10, "bold"),
            padx=16,
            pady=8,
        )
        self.white_radio.pack(side="left", fill="x", expand=True, padx=(6, 0))

        tk.Label(
            panel,
            text="每手模拟",
            bg=PANEL_COLOR,
            fg=MUTED_TEXT,
            font=("Sans", 9, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.simulations_box = ttk.Combobox(
            panel,
            textvariable=self.simulations_var,
            values=(64, 128, 256, 512, 1024, 2048, 10000, 50000, 100000),
            state="readonly",
            font=("Sans", 10),
        )
        self.simulations_box.pack(fill="x", pady=(8, 24))

        self.new_button = tk.Button(
            panel,
            text="新局",
            command=self.new_game,
            bg=ACCENT,
            fg="white",
            activebackground="#b63d33",
            activeforeground="white",
            relief="flat",
            bd=0,
            font=("Sans", 11, "bold"),
            pady=10,
        )
        self.new_button.pack(fill="x")
        self.undo_button = tk.Button(
            panel,
            text="悔棋",
            command=self.undo_turn,
            bg="#353a36",
            fg=PANEL_TEXT,
            activebackground="#484e49",
            activeforeground=PANEL_TEXT,
            relief="flat",
            bd=0,
            font=("Sans", 10),
            pady=9,
        )
        self.undo_button.pack(fill="x", pady=(8, 0))
        self.zoom_button = tk.Button(
            panel,
            text="局部视图 19×19",
            command=self._toggle_view,
            bg="#353a36",
            fg=PANEL_TEXT,
            activebackground="#484e49",
            activeforeground=PANEL_TEXT,
            relief="flat",
            bd=0,
            font=("Sans", 10),
            pady=9,
        )
        self.zoom_button.pack(fill="x", pady=(8, 0))
        self.dual_button = tk.Button(
            panel,
            text="玩家双控（双方）",
            command=self.toggle_dual_play,
            bg="#353a36",
            fg=PANEL_TEXT,
            activebackground="#484e49",
            activeforeground=PANEL_TEXT,
            relief="flat",
            bd=0,
            font=("Sans", 10),
            pady=9,
        )
        self.dual_button.pack(fill="x", pady=(8, 0))

        tk.Label(
            panel,
            text=f"模型  {self.checkpoint.name}\n设备  {self.device}",
            bg=PANEL_COLOR,
            fg="#787e79",
            font=("Sans", 8),
            justify="left",
            anchor="sw",
        ).pack(side="bottom", fill="x")

    def _active_cell(self) -> int:
        if self.view_mode == "full":
            return self.cell
        return max(self.cell, min(48, (self.board_pixels - 2 * self.padding) // 18))

    def _active_padding(self) -> int:
        if self.view_mode == "full":
            return self.padding
        return max(2, min(self.padding, self._active_cell() // 2))

    def _board_bounds(self) -> tuple[int, int, int, int]:
        if self.view_mode == "full":
            return 0, 0, SIZE - 1, SIZE - 1
        half = 9
        cx = min(max(round(self.view_center[0]), half), SIZE - 1 - half)
        cy = min(max(round(self.view_center[1]), half), SIZE - 1 - half)
        return cx - half, cy - half, cx + half, cy + half

    def _point_pixels(self, x: int, y: int) -> tuple[int, int]:
        min_x, min_y, _, _ = self._board_bounds()
        cell = self._active_cell()
        pad = self._active_padding()
        return pad + (x - min_x) * cell, pad + (y - min_y) * cell

    def _draw_board(self) -> None:
        self.canvas.delete("all")
        min_x, min_y, max_x, max_y = self._board_bounds()
        cell = self._active_cell()
        pad = self._active_padding()
        start = pad
        end_x = pad + (max_x - min_x) * cell
        end_y = pad + (max_y - min_y) * cell
        for coordinate in range(min_x, max_x + 1):
            offset = pad + (coordinate - min_x) * cell
            self.canvas.create_line(
                offset, start, offset, end_y, fill=GRID_COLOR, width=1, tags="grid"
            )
        for coordinate in range(min_y, max_y + 1):
            offset = pad + (coordinate - min_y) * cell
            self.canvas.create_line(
                start, offset, end_x, offset, fill=GRID_COLOR, width=1, tags="grid"
            )

        radius = max(3, cell * 0.43)
        for x, y in self.state.stones:
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                continue
            color = self.state.board[x, y]
            px, py = self._point_pixels(x, y)
            fill = "#f5f3e8" if color == WHITE else "#161817"
            outline = "#5d605b" if color == WHITE else "#050606"
            self.canvas.create_oval(
                px - radius,
                py - radius,
                px + radius,
                py + radius,
                fill=fill,
                outline=outline,
                width=1,
                tags="stone",
            )

        if self.last_move is not None:
            px, py = self._point_pixels(*self.last_move)
            marker = max(1.5, cell * 0.17)
            self.canvas.create_oval(
                px - marker,
                py - marker,
                px + marker,
                py + marker,
                fill=ACCENT,
                outline="",
                tags="last",
            )

    def _nearest_move(self, pixel_x: int, pixel_y: int) -> tuple[int, int] | None:
        min_x, min_y, _, _ = self._board_bounds()
        cell = self._active_cell()
        pad = self._active_padding()
        x = round((pixel_x - pad) / cell) + min_x
        y = round((pixel_y - pad) / cell) + min_y
        if 0 <= x < SIZE and 0 <= y < SIZE:
            return x, y
        return None

    def _pan_view(self, pixel_dx: int, pixel_dy: int) -> None:
        cell = self._active_cell()
        half = 9
        self.view_center[0] = min(
            max(self.view_center[0] - pixel_dx / cell, half), SIZE - 1 - half
        )
        self.view_center[1] = min(
            max(self.view_center[1] - pixel_dy / cell, half), SIZE - 1 - half
        )

    def _enter_zoom(self, anchor: tuple[int, int] | None = None) -> None:
        self.view_mode = "zoom"
        half = 9
        if anchor is None:
            anchor = self.last_move or (CENTER, CENTER)
        self.view_center[0] = min(max(float(anchor[0]), half), SIZE - 1 - half)
        self.view_center[1] = min(max(float(anchor[1]), half), SIZE - 1 - half)
        self.zoom_button.configure(text="全景视图 65×65")

    def _exit_zoom(self) -> None:
        self.view_mode = "full"
        self.zoom_button.configure(text="局部视图 19×19")

    def _toggle_view(self) -> None:
        if self.view_mode == "full":
            self._enter_zoom()
        else:
            self._exit_zoom()
        self._draw_board()

    def _on_canvas_press(self, event: tk.Event) -> None:
        self._drag_start = (event.x, event.y)
        self._drag_distance = 0

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]
        self._drag_distance = max(self._drag_distance, abs(dx) + abs(dy))
        if self.view_mode == "zoom" and self._drag_distance > 6:
            self._pan_view(dx, dy)
            self._drag_start = (event.x, event.y)
            self._draw_board()

    def _on_canvas_release(self, event: tk.Event) -> None:
        self._drag_start = None
        if self._drag_distance > 6:
            return  # was a drag-pan, not a click
        move = self._nearest_move(event.x, event.y)
        if move is not None:
            self.play_human(move)

    def _on_canvas_wheel(self, event: tk.Event) -> None:
        if event.delta > 0 and self.view_mode == "full":
            self._enter_zoom(self._nearest_move(event.x, event.y))
            self._draw_board()
        elif event.delta < 0 and self.view_mode == "zoom":
            self._exit_zoom()
            self._draw_board()

    def _on_canvas_motion(self, event: tk.Event) -> None:
        self.canvas.delete("hover")
        if self.view_mode == "zoom" and self._drag_distance > 6:
            return
        move = self._nearest_move(event.x, event.y)
        if (
            move is None
            or self.thinking
            or self.game_over
            or (
                not self.self_play_mode
                and self.current_player != self.human_color
            )
            or not self.state.is_legal(move, self.current_player)
        ):
            return
        px, py = self._point_pixels(*move)
        radius = max(3, self._active_cell() * 0.4)
        self.canvas.create_oval(
            px - radius,
            py - radius,
            px + radius,
            py + radius,
            fill=HOVER,
            outline="",
            stipple="gray50",
            tags="hover",
        )

    def play_human(self, move: tuple[int, int]) -> None:
        if self.thinking or self.game_over:
            return
        if not self.self_play_mode and self.current_player != self.human_color:
            return
        if not self.state.is_legal(move, self.current_player):
            return
        self._apply_move(move, self.current_player)
        if not self.game_over and not self.self_play_mode:
            self.root.after(120, self._start_ai)

    def _apply_move(self, move: tuple[int, int], player: int) -> None:
        self.state.play(move, player)
        self.history.append(move)
        self.last_move = move
        result = self.state.result_after_play(player)
        if result is not None:
            self.game_over = True
            if result == 0:
                self.status_var.set("和棋")
                self.detail_var.set(
                    f"第 {len(self.history)} 手  ·  {move[0]},{move[1]}  ·  环大小相等"
                )
            elif result == BLACK and self.state.white_ring_score:
                self.status_var.set("狙击成功 · 黑方获胜")
                self.detail_var.set(
                    f"第 {len(self.history)} 手  ·  {move[0]},{move[1]}  ·  "
                    f"黑反杀(白环{self.state.white_ring_score}点)"
                )
            else:
                self.status_var.set(f"{color_name(result)}获胜")
                detail = f"第 {len(self.history)} 手  ·  {move[0]},{move[1]}"
                self.detail_var.set(detail)
        elif self.state.extension_active:
            self.current_player = WHITE if player == BLACK else BLACK
            round_label = self._extension_round_label(
                self.state.extension_plies_left
            )
            self.status_var.set(f"白方率先成环 · 狙击{round_label}回合")
            self.detail_var.set(
                f"白环{self.state.white_ring_score}点  ·  "
                f"{color_name(self.current_player)}行棋\n"
                "狙击成功，黑方获胜；否则白方获胜；环点相等则和棋"
            )
        else:
            self.current_player = WHITE if player == BLACK else BLACK
            self._update_status()
        print(
            f"gui_move ply={len(self.history)} player={player} "
            f"move={move[0]},{move[1]} game_over={str(self.game_over).lower()} "
            "history=" + ";".join(f"{x},{y}" for x, y in self.history),
            flush=True,
        )
        self._draw_board()
        self._update_controls()

    def _start_ai(self) -> None:
        if self.thinking or self.game_over or self.current_player == self.human_color:
            return
        self.thinking = True
        self.search_token += 1
        token = self.search_token
        history = self.history.copy()
        state = self.state.copy()
        player = self.current_player
        simulations = int(self.simulations_var.get())
        self.status_var.set(f"{color_name(player)}思考中")
        self.detail_var.set(f"PUCT  {simulations} 次模拟")
        self._update_controls()

        def search() -> None:
            try:
                result = neural_search(
                    self.model,
                    self.extension,
                    history,
                    simulations,
                    min(128, simulations),
                    self.device,
                    1.5,
                    0.3,
                    0.0,
                    self.numpy_random,
                )
                policy = visit_policy(result)
                if policy.sum() > 0:
                    index = int(np.argmax(policy))
                    move = (index // SIZE, index % SIZE)
                else:
                    move = fallback_move(state, player, self.random)
                child = next(
                    (
                        item
                        for item in result["children"]
                        if tuple(item["move"]) == move
                    ),
                    None,
                )
                value = 0.0
                if child and child["visits"]:
                    value = child["value_sum"] / child["visits"]
                self.result_queue.put((token, move, value, None))
            except Exception as error:  # The UI reports worker failures in the main thread.
                self.result_queue.put((token, None, 0.0, str(error)))

        threading.Thread(target=search, daemon=True).start()

    def _poll_ai(self) -> None:
        try:
            while True:
                token, move, value, error = self.result_queue.get_nowait()
                if token != self.search_token:
                    continue
                self.thinking = False
                if error is not None:
                    self.status_var.set("AI 搜索失败")
                    self.detail_var.set(error)
                    self._update_controls()
                    continue
                if move is not None and self.state.is_legal(move, self.current_player):
                    ai_player = self.current_player
                    self._apply_move(move, ai_player)
                    if not self.game_over:
                        self.detail_var.set(
                            f"AI  {move[0]},{move[1]}  ·  黑方值 {value:+.3f}"
                        )
        except queue.Empty:
            pass
        self.root.after(80, self._poll_ai)

    def _update_status(self) -> None:
        self.status_var.set(f"{color_name(self.current_player)}行棋")
        role = (
            "你"
            if self.self_play_mode or self.current_player == self.human_color
            else "AI"
        )
        self.detail_var.set(f"{role}  ·  第 {len(self.history) + 1} 手")

    def _update_controls(self) -> None:
        state = "disabled" if self.thinking else "normal"
        self.new_button.configure(state=state)
        self.undo_button.configure(
            state="normal" if self.history and not self.thinking else "disabled"
        )
        self.dual_button.configure(state=state)
        if self.self_play_mode:
            self.black_radio.configure(state="disabled")
            self.white_radio.configure(state="disabled")
        else:
            self.black_radio.configure(state=state)
            self.white_radio.configure(state=state)
        self.simulations_box.configure(state="disabled" if self.thinking else "readonly")

    def toggle_dual_play(self) -> None:
        if self.thinking:
            return
        self.self_play_mode = not self.self_play_mode
        self.dual_button.configure(
            text="退出双控（AI）" if self.self_play_mode else "玩家双控（双方）",
            bg=ACCENT if self.self_play_mode else "#353a36",
            fg="white" if self.self_play_mode else PANEL_TEXT,
        )
        self.new_game()

    def _extension_round_label(self, plies_left: int) -> str:
        played = EXTENSION_PLIES - plies_left
        round_index = played // 2 + 1
        if round_index == 1:
            return "一"
        if round_index == 2:
            return "二"
        return "终"

    def new_game(self) -> None:
        if self.thinking:
            return
        self.search_token += 1
        self.state = GameState()
        self.history = []
        self.current_player = BLACK
        self.human_color = BLACK if self.human_color_var.get() == "black" else WHITE
        self.game_over = False
        self.last_move = (CENTER, CENTER)
        self._draw_board()
        self._update_status()
        self._update_controls()
        if self.human_color == WHITE and not self.self_play_mode:
            self.root.after(180, self._start_ai)

    def undo_turn(self) -> None:
        if self.thinking or not self.history:
            return
        self.game_over = False
        while self.history:
            move = self.history.pop()
            color = int(self.state.board[move])
            self.state.undo(move)
            self.current_player = color
            if self.current_player == self.human_color:
                break
        self.last_move = self.history[-1] if self.history else (CENTER, CENTER)
        self._draw_board()
        self._update_status()
        self._update_controls()

    def _poll_smoke_test(self) -> None:
        if not self.thinking and len(self.history) >= 2:
            played_moves = self.history.copy()
            if self.screenshot is not None:
                from PIL import ImageGrab

                self.root.update_idletasks()
                x = self.root.winfo_rootx()
                y = self.root.winfo_rooty()
                width = self.root.winfo_width()
                height = self.root.winfo_height()
                ImageGrab.grab((x, y, x + width, y + height)).save(self.screenshot)
            self.undo_turn()
            if self.history:
                raise RuntimeError("GUI undo smoke test did not restore the initial position")
            print(
                f"gui-smoke-test: ok moves={played_moves} undo=ok "
                f"canvas_items={len(self.canvas.find_all())}"
            )
            self.root.destroy()
            return
        if time.monotonic() - self.smoke_started > 60:
            print("gui-smoke-test: timed out")
            self.root.destroy()
            return
        self.root.after(120, self._poll_smoke_test)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--screenshot", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if not arguments.checkpoint.exists():
        raise RuntimeError(f"checkpoint does not exist: {arguments.checkpoint}")
    root = tk.Tk()
    try:
        QuanqiGui(
            root,
            arguments.checkpoint,
            arguments.device,
            arguments.simulations,
            arguments.smoke_test,
            arguments.screenshot,
        )
    except Exception as error:
        root.withdraw()
        messagebox.showerror("圈棋", str(error))
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
