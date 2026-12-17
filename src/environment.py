"""Środowisko Gymnasium dla gry Saper (Minesweeper) do uczenia ze wzmocnieniem."""

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from config import CELL_FLAGGED, CELL_HIDDEN, DEFAULT_REWARDS
from game_logic import MinesweeperGame


class MinesweeperEnv(gym.Env):
    """Środowisko RL dla gry Saper zgodne z API Gymnasium."""

    # metadata = {"render_modes": ["human", "ansi"], "render_fps": 10}

    def __init__(
        self,
        rows: int = 9,
        columns: int = 9,
        num_mines: int = 10,
        allow_flags: bool = False,
        max_steps: Optional[int] = None,
        safe_zone: bool = True,
        rewards: Optional[Dict[str, float]] = None,
        # render_mode: Optional[str] = None,
    ) -> None:
        """Inicjalizuje środowisko gry Saper."""
        super().__init__()

        ## do usunięcia/ modyfikacji
        # if render_mode is not None and render_mode not in self.metadata["render_modes"]:
        #     raise ValueError(
        #         f"Nieobsługiwany tryb renderowania: {render_mode}. "
        #         f"Dostępne tryby: {self.metadata['render_modes']}."
        #     )

        if max_steps is not None and max_steps <= 0:
            raise ValueError("Parametr max_steps musi być liczbą dodatnią.")

        # Parametry planszy i konfiguracji środowiska
        self.rows: int = rows
        self.columns: int = columns
        self.num_mines: int = num_mines
        self.allow_flags: bool = allow_flags
        self.safe_zone: bool = safe_zone

        # Kopia słownika nagród z możliwością nadpisania wybranych kluczy
        self.rewards: Dict[str, float] = {**DEFAULT_REWARDS, **(rewards or {})}

        self._num_cells: int = self.rows * self.columns
        if max_steps is not None:
            self.max_steps: int = max_steps
        else:
            self.max_steps: int = 2 * self._num_cells

        # Instancja logiki gry (waliduje rows, columns oraz num_mines)
        self.game: MinesweeperGame = MinesweeperGame(
            rows=self.rows,
            cols=self.columns,
            num_mines=self.num_mines,
            safe_zone=self.safe_zone,
        )

        # Przestrzeń obserwacji: macierz (rows, columns) o wartościach z [-2, 8]
        # -2: flaga, -1: zakryte, 0: puste, 1..8: liczba sąsiednich min
        self.observation_space: spaces.Box = spaces.Box(
            low=CELL_FLAGGED,
            high=8,
            shape=(self.rows, self.columns),
            dtype=np.int8,
        )

        # Przestrzeń akcji:
        # allow_flags=False -> 0 .. N-1 (odsłonięcie pola)
        # allow_flags=True  -> 0 .. N-1 (odsłonięcie), N .. 2N-1 (przełączenie flagi)
        num_actions = 2 * self._num_cells if self.allow_flags else self._num_cells
        self.action_space: spaces.Discrete = spaces.Discrete(num_actions)

        # Pola pomocnicze do eksperymentów i metryk
        self.total_safe_cells: int = self._num_cells - self.num_mines
        self.num_steps: int = 0
        self.revealed_after_first_move: int = 0
        self.total_revealed_cells: int = 0

        # self.render_mode: Optional[str] = render_mode

    def _get_obs(self) -> np.ndarray:
        """Zwraca kopię aktualnej planszy obserwacji jako tablicę NumPy typu int8."""
        return np.array(self.game.get_observation(), dtype=np.int8, copy=True)

    def get_info(self) -> Dict[str, Any]:
        """Zwraca słownik metryk bieżącego epizodu."""
        remaining_after_first = self.total_safe_cells - self.revealed_after_first_move
        if self.revealed_after_first_move == 0:
            agent_revealed_pct = 0.0
        elif remaining_after_first <= 0:
            agent_revealed_pct = 100.0 if self.game.won else 0.0
        else:
            agent_revealed = max(0, self.total_revealed_cells - self.revealed_after_first_move)
            agent_revealed_pct = (agent_revealed / remaining_after_first) * 100.0

        return {
            "won": bool(self.game.won),
            "revealed_safe_cells": self.total_revealed_cells,
            "total_safe_cells": self.total_safe_cells,
            "revealed_after_first_move": self.revealed_after_first_move,
            "agent_revealed_pct": round(agent_revealed_pct, 2),
            "num_steps": self.num_steps,
        }

    def action_masks(self) -> np.ndarray:
        """Zwraca wektor bool (True = legalny ruch, False = nielegalny)."""
        if self.game.game_over:
            return np.zeros(self.action_space.n, dtype=bool)

        revealed = np.asarray(self.game.revealed, dtype=bool)
        flagged = np.asarray(self.game.flagged, dtype=bool)

        reveal_mask = (~revealed & ~flagged).ravel()
        if not self.allow_flags:
            return reveal_mask

        flag_mask = (~revealed).ravel()
        return np.concatenate([reveal_mask, flag_mask])

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resetuje środowisko z powtarzalną sekwencją plansz i zeruje liczniki."""
        super().reset(seed=seed)

        # Losujemy nowe ziarno epizodu z self.np_random (powtarzalna seria różnych plansz)
        episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.game.reset(seed=episode_seed)

        self.num_steps = 0
        self.revealed_after_first_move = 0
        self.total_revealed_cells = 0

        return self._get_obs(), self.get_info()

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Wykonuje pojedynczy krok w środowisku."""
        self.num_steps += 1
        action = int(action)

        # Dekodowanie akcji: 0..N-1 -> odsłonięcie, N..2N-1 -> flaga
        is_flag_action = self.allow_flags and action >= self._num_cells
        cell_idx = action % self._num_cells
        row, col = divmod(cell_idx, self.columns)

        mask = self.action_masks()
        if not (0 <= action < self.action_space.n) or not mask[action]:
            reward = self.rewards["invalid"]
        elif is_flag_action:
            self.game.toggle_flag(row, col)
            reward = self.rewards["flag"]
        else:
            result = self.game.reveal(row, col)
            if result["hit_mine"]:
                reward = self.rewards["loss"]
            else:
                newly_revealed = int(result["newly_revealed"])
                if self.revealed_after_first_move == 0:
                    self.revealed_after_first_move = newly_revealed
                self.total_revealed_cells += newly_revealed
                reward = self.rewards["win"] if result["won"] else self.rewards["safe"]

        terminated = bool(self.game.game_over)
        truncated = (not terminated) and (self.num_steps >= self.max_steps)

        return self._get_obs(), float(reward), terminated, truncated, self.get_info()

    # def render(self) -> Optional[str]:
    #     """Renderuje bieżący stan planszy w trybie tekstowym ('ansi' / 'human')."""
    #     if self.render_mode is None:
    #         return None
    #
    #     obs = self._get_obs()
    #     symbols = {CELL_HIDDEN: ".", CELL_FLAGGED: "F"}
    #     lines = [
    #         " ".join(symbols.get(int(val), str(int(val))) for val in row)
    #         for row in obs
    #     ]
    #     board_str = "\n".join(lines)
    #
    #     if self.render_mode == "human":
    #         print(board_str)
    #         return None
    #     return board_str
    #
    # def close(self) -> None:
    #     """Zwalnia zasoby używane przez środowisko."""
    #     pass
