from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from config import CELL_FLAGGED, CELL_HIDDEN
from game_logic import MinesweeperGame


class MinesweeperEnv(gym.Env):

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 10}

    def __init__(
        self,
        rows: int = 9,
        columns: int = 9,
        num_mines: int = 10,
        allow_flags: bool = False,
        max_steps: Optional[int] = None,
        safe_zone: bool = True,
        render_mode: Optional[str] = None,
    ) -> None:

        
        super().__init__()

        ## do usunięcia/ modyfikacji
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Nieobsługiwany tryb renderowania: {render_mode}. "
                f"Dostępne tryby: {self.metadata['render_modes']}."
            )

        if max_steps is not None and max_steps <= 0:
            raise ValueError("Parametr max_steps musi być liczbą dodatnią.")

        # Parametry planszy i konfiguracji środowiska
        self.rows: int = rows
        self.columns: int = columns
        self.num_mines: int = num_mines
        self.allow_flags: bool = allow_flags
        self.safe_zone: bool = safe_zone
        self.render_mode: Optional[str] = render_mode

        num_cells = self.rows * self.columns
        self.max_steps: int = (
            max_steps if max_steps is not None else (2 * num_cells if allow_flags else num_cells)
        )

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
        num_actions = 2 * num_cells if self.allow_flags else num_cells
        self.action_space: spaces.Discrete = spaces.Discrete(num_actions)

        # Pola pomocnicze do eksperymentów i metryk
        self.total_safe_cells: int = num_cells - self.num_mines
        self.num_steps: int = 0
        self.revealed_after_first_move: int = 0
        self.total_revealed_cells: int = 0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resetuje środowisko do stanu początkowego."""
        pass

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Wykonuje pojedynczy krok w środowisku."""
        pass

    def render(self) -> Optional[str]:
        """Renderuje bieżący stan planszy."""
        pass

    def close(self) -> None:
        """Zwalnia zasoby używane przez środowisko."""
        pass
