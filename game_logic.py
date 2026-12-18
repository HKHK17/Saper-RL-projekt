"""Czysta logika gry Saper (Minesweeper) niezależna od interfejsu graficznego."""

from collections import deque
from typing import Dict, Optional, Set, Tuple
import numpy as np

from config import CELL_EMPTY, CELL_FLAGGED, CELL_HIDDEN, MAX_MINES


class MinesweeperGame:
    """Implementacja standardowych zasad gry Saper.

    Przechowuje pełny stan środowiska (układ min) oraz generuje macierz
    obserwacji dla gracza lub agenta RL.
    """

    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        num_mines: int = 10,
        safe_zone: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        """Inicjalizuje instancję gry.

        Args:
            rows: Liczba wierszy planszy (H).
            cols: Liczba kolumn planszy (W).
            num_mines: Liczba min na planszy (maksymalnie 100).
            safe_zone: Jeśli True, pierwszy ruch gwarantuje brak min na klikniętym
                polu oraz jego 8 sąsiadach (otwiera kaskadę).
            seed: Opcjonalne ziarno generatora losowego dla powtarzalności.

        Raises:
            ValueError: Gdy parametry planszy lub liczba min są nieprawidłowe.
        """
        if rows < 2 or cols < 2:
            raise ValueError("Plansza musi mieć wymiary co najmniej 2x2.")
        if num_mines < 1 or num_mines > MAX_MINES:
            raise ValueError(f"Liczba min musi mieścić się w przedziale 1..{MAX_MINES}.")
        if num_mines >= rows * cols:
            raise ValueError("Liczba min musi być mniejsza niż liczba pól na planszy.")

        self.rows = rows
        self.cols = cols
        self.num_mines = num_mines
        self.safe_zone = safe_zone
        self._rng = np.random.default_rng(seed)

        # Stan planszy inicjalizowany w reset()
        self.mines: np.ndarray = np.zeros((rows, cols), dtype=bool)
        self.adjacent_counts: np.ndarray = np.zeros((rows, cols), dtype=np.int8)
        self.revealed: np.ndarray = np.zeros((rows, cols), dtype=bool)
        self.flagged: np.ndarray = np.zeros((rows, cols), dtype=bool)
        self.question_marks: np.ndarray = np.zeros((rows, cols), dtype=bool)

        self.mines_placed: bool = False
        self.game_over: bool = False
        self.won: bool = False
        self.detonated_cell: Optional[Tuple[int, int]] = None

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Resetuje planszę do stanu początkowego.

        Args:
            seed: Opcjonalne nowe ziarno generatora losowego.

        Returns:
            Początkowa macierz obserwacji (same wartości -1).
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.mines.fill(False)
        self.adjacent_counts.fill(0)
        self.revealed.fill(False)
        self.flagged.fill(False)
        self.question_marks.fill(False)

        self.mines_placed = False
        self.game_over = False
        self.won = False
        self.detonated_cell = None

        return self.get_observation()

    def _get_neighbors(self, row: int, col: int) -> list[Tuple[int, int]]:
        """Zwraca listę poprawnych współrzędnych sąsiadów pola (8-sąsiedztwo)."""
        neighbors = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    neighbors.append((nr, nc))
        return neighbors

    def _place_mines(self, first_row: int, first_col: int) -> None:
        """Rozmieszcza miny po pierwszym ruchu, gwarantując bezpieczny start."""
        excluded: Set[Tuple[int, int]] = {(first_row, first_col)}

        if self.safe_zone:
            zone = excluded.union(self._get_neighbors(first_row, first_col))
            # Użyj strefy 3x3 tylko jeśli na reszcie planszy zmieszczą się wszystkie miny
            if self.rows * self.cols - len(zone) >= self.num_mines:
                excluded = zone

        candidates = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in excluded
        ]

        chosen_indices = self._rng.choice(len(candidates), size=self.num_mines, replace=False)
        for idx in chosen_indices:
            r, c = candidates[idx]
            self.mines[r, c] = True

        # Oblicz liczbę sąsiednich min dla każdego pola
        for r in range(self.rows):
            for c in range(self.cols):
                if not self.mines[r, c]:
                    self.adjacent_counts[r, c] = sum(
                        1 for nr, nc in self._get_neighbors(r, c) if self.mines[nr, nc]
                    )

        self.mines_placed = True

    def reveal(self, row: int, col: int) -> Dict[str, object]:
        """Odsłania pole (row, col) wraz z ewentualną kaskadą pustych pól.

        Po odsłonięciu wszystkich bezpiecznych pól automatycznie oznacza
        pozostałe miny flagami.
        """
        if self.game_over or not (0 <= row < self.rows and 0 <= col < self.cols):
            return self._step_result(valid=False)

        if self.revealed[row, col] or self.flagged[row, col]:
            return self._step_result(valid=False)

        if not self.mines_placed:
            self._place_mines(row, col)

        if self.mines[row, col]:
            self.revealed[row, col] = True
            self.question_marks[row, col] = False
            self.detonated_cell = (row, col)
            self.game_over = True
            self.won = False
            return self._step_result(valid=True, hit_mine=True, newly_revealed=1)

        newly_revealed = self._flood_fill(row, col)

        # Sprawdzenie zwycięstwa i automatyczne oflagowanie pozostałych min
        total_safe = self.rows * self.cols - self.num_mines
        if int(np.sum(self.revealed)) == total_safe:
            self.game_over = True
            self.won = True
            self.flagged[self.mines] = True
            self.question_marks[self.mines] = False

        return self._step_result(valid=True, newly_revealed=newly_revealed)

    def _flood_fill(self, start_row: int, start_col: int) -> int:
        """Odsłania kaskadowo spójny obszar pustych pól (wartość 0) i ich brzeg."""
        queue = deque([(start_row, start_col)])
        count = 0

        while queue:
            r, c = queue.popleft()
            if self.revealed[r, c] or self.flagged[r, c]:
                continue

            self.revealed[r, c] = True
            self.question_marks[r, c] = False
            count += 1

            if self.adjacent_counts[r, c] == CELL_EMPTY:
                for nr, nc in self._get_neighbors(r, c):
                    if not self.revealed[nr, nc] and not self.flagged[nr, nc]:
                        queue.append((nr, nc))

        return count

    def toggle_flag(self, row: int, col: int) -> bool:
        """Stawia lub zdejmuje flagę na zakrytym polu (wariant dla agenta RL)."""
        if self.game_over or not (0 <= row < self.rows and 0 <= col < self.cols):
            return False
        if self.revealed[row, col]:
            return False

        self.question_marks[row, col] = False
        self.flagged[row, col] = not self.flagged[row, col]
        return True

    def cycle_mark(self, row: int, col: int) -> str:
        """Przełącza oznaczenie zakrytego pola w cyklu: brak -> flaga -> '?' -> brak.

        Args:
            row: Indeks wiersza.
            col: Indeks kolumny.

        Returns:
            Nowy stan oznaczenia: 'flag', 'question', 'none' lub 'invalid'.
        """
        if self.game_over or not (0 <= row < self.rows and 0 <= col < self.cols):
            return "invalid"
        if self.revealed[row, col]:
            return "invalid"

        if not self.flagged[row, col] and not self.question_marks[row, col]:
            self.flagged[row, col] = True
            return "flag"
        if self.flagged[row, col]:
            self.flagged[row, col] = False
            self.question_marks[row, col] = True
            return "question"

        self.question_marks[row, col] = False
        return "none"

    def get_observation(self) -> np.ndarray:
        """Zwraca aktualną macierz obserwacji (H x W) widoczną dla gracza/agenta.

        Kodowanie wartości:
            -1: pole zakryte
            -2: pole oflagowane
             0: pole puste (odsłonięte)
            1-8: liczba min w sąsiedztwie
        """
        obs = np.full((self.rows, self.cols), CELL_HIDDEN, dtype=np.int8)
        obs[self.flagged] = CELL_FLAGGED
        obs[self.revealed] = self.adjacent_counts[self.revealed]
        return obs

    @property
    def flagged_count(self) -> int:
        """Liczba pól aktualnie oznaczonych flagą."""
        return int(np.sum(self.flagged))

    @property
    def remaining_mines(self) -> int:
        """Szacowana liczba pozostałych min (liczba min minus liczba flag)."""
        return self.num_mines - self.flagged_count

    def _step_result(
        self,
        valid: bool,
        hit_mine: bool = False,
        newly_revealed: int = 0,
    ) -> Dict[str, object]:
        """Tworzy ustandaryzowany słownik wyniku pojedynczej akcji."""
        return {
            "valid": valid,
            "hit_mine": hit_mine,
            "won": self.won,
            "newly_revealed": newly_revealed,
            "game_over": self.game_over,
        }
