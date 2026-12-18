from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .BaseAgent import BaseAgent
from config import CELL_FLAGGED, CELL_HIDDEN


class ProbabilisticHeuristicAgent(BaseAgent):
    """Agent heurystyczny dla Sapera oparty na rachunku prawdopodobieństwa
    i polityce najmniejszego ryzyka (bez dostępu do macierzy min).
    """

    def __init__(
        self,
        name: str = "ProbabilisticHeuristicAgent",
        num_mines: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(name=name)
        self.num_mines = num_mines
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """Resetuje stan wewnętrzny agenta przed nowym epizodem."""
        pass

    @staticmethod
    def _get_neighbors(row: int, col: int, rows: int, cols: int) -> List[Tuple[int, int]]:
        """Zwraca listę współrzędnych 8 sąsiadów pola."""
        neighbors = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    neighbors.append((nr, nc))
        return neighbors

    def _deduce_known_mines_and_safe(
        self, obs: np.ndarray
    ) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
        """Iteracyjnie wyznacza pewne miny (P=1) oraz pewne bezpieczne pola (P=0)."""
        rows, cols = obs.shape
        known_mines: Set[Tuple[int, int]] = set(
            zip(*np.where(obs == CELL_FLAGGED))
        )
        safe_cells: Set[Tuple[int, int]] = set()

        # Powtarzamy dedukcję, dopóki znajdujemy nowe pewne miny
        changed = True
        while changed:
            changed = False
            for r in range(rows):
                for c in range(cols):
                    val = int(obs[r, c])
                    if val <= 0:
                        continue

                    neighbors = self._get_neighbors(r, c, rows, cols)
                    mine_neighbors = [n for n in neighbors if n in known_mines]
                    hidden_neighbors = [
                        n for n in neighbors
                        if obs[n] == CELL_HIDDEN and n not in known_mines
                    ]

                    if not hidden_neighbors:
                        continue

                    remaining_mines = val - len(mine_neighbors)

                    # Wszystkie pozostałe zakryte pola to pewne miny
                    if remaining_mines == len(hidden_neighbors):
                        for cell in hidden_neighbors:
                            if cell not in known_mines:
                                known_mines.add(cell)
                                changed = True
                    # Wszystkie miny w sąsiedztwie są już znane -> reszta jest bezpieczna
                    elif remaining_mines <= 0:
                        safe_cells.update(hidden_neighbors)

        return known_mines, safe_cells

    def _estimate_mine_probabilities(
        self, obs: np.ndarray, known_mines: Set[Tuple[int, int]]
    ) -> Dict[Tuple[int, int], float]:
        """Szacuje prawdopodobieństwo wystąpienia miny dla zakrytych pól."""
        rows, cols = obs.shape
        probs: Dict[Tuple[int, int], float] = {}

        # 1. Lokalne prawdopodobieństwa z odkrytych cyfr (granica planszy)
        for r in range(rows):
            for c in range(cols):
                val = int(obs[r, c])
                if val <= 0:
                    continue

                neighbors = self._get_neighbors(r, c, rows, cols)
                mine_count = sum(1 for n in neighbors if n in known_mines)
                hidden_neighbors = [
                    n for n in neighbors
                    if obs[n] == CELL_HIDDEN and n not in known_mines
                ]

                if not hidden_neighbors:
                    continue

                remaining_mines = max(0, val - mine_count)
                local_prob = remaining_mines / len(hidden_neighbors)

                # Konserwatywna ocena ryzyka: przyjmujemy najwyższe oszacowane ryzyko
                for cell in hidden_neighbors:
                    probs[cell] = max(probs.get(cell, 0.0), local_prob)

        # 2. Globalne prawdopodobieństwo bazowe dla pól z dala od odkrytej granicy
        unknown_cells = [
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if obs[r, c] == CELL_HIDDEN and (r, c) not in known_mines
        ]

        if self.num_mines is not None and unknown_cells:
            rem_total_mines = max(0, self.num_mines - len(known_mines))
            default_prob = min(1.0, rem_total_mines / len(unknown_cells))
        else:
            # Jeśli liczba min nie jest podana, przyjmujemy neutralne ryzyko bazowe
            default_prob = 0.2

        for cell in unknown_cells:
            if cell not in probs:
                probs[cell] = default_prob

        return probs

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
    ) -> int:
        """Wybiera akcję odsłonięcia pola o najmniejszym ryzyku trafienia na minę."""
        rows, cols = obs.shape
        num_cells = rows * cols

        # Legalne akcje odsłonięcia (indeksy 0 .. N-1)
        if action_mask is not None:
            reveal_mask = action_mask[:num_cells]
            legal_cells = {
                divmod(int(idx), cols) for idx in np.where(reveal_mask)[0]
            }
        else:
            legal_cells = set(zip(*np.where(obs == CELL_HIDDEN)))

        # Pierwszy ruch (plansza w całości zakryta) -> wybór losowy
        if np.all(obs == CELL_HIDDEN):
            chosen = list(legal_cells)[int(self._rng.integers(len(legal_cells)))]
            return chosen[0] * cols + chosen[1]

        # Krok 1: Dedukcja deterministyczna
        known_mines, safe_cells = self._deduce_known_mines_and_safe(obs)
        legal_safe = list(safe_cells & legal_cells)
        if legal_safe:
            chosen = legal_safe[int(self._rng.integers(len(legal_safe)))]
            return chosen[0] * cols + chosen[1]

        # Krok 2: Polityka najmniejszego ryzyka (minimalizacja P(mina))
        probs = self._estimate_mine_probabilities(obs, known_mines)
        candidates = [cell for cell in legal_cells if cell in probs]

        if not candidates:
            # Sytuacja awaryjna (np. same znane miny w legal_cells)
            candidates = list(legal_cells)
            chosen = candidates[int(self._rng.integers(len(candidates)))]
            return chosen[0] * cols + chosen[1]

        min_prob = min(probs[cell] for cell in candidates)
        best_cells = [
            cell for cell in candidates if np.isclose(probs[cell], min_prob)
        ]

        chosen = best_cells[int(self._rng.integers(len(best_cells)))]
        return chosen[0] * cols + chosen[1]
