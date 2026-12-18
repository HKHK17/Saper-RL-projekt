"""Konfiguracja gry Saper (stałe obserwacji, kolory UI, poziomy trudności)."""

from typing import Dict, Tuple

# Stałe reprezentacji obserwacji (zgodne z sekcją 3.2 raportu RL)
CELL_HIDDEN: int = -1
CELL_FLAGGED: int = -2
CELL_EMPTY: int = 0

# Maksymalna dopuszczalna liczba min
MAX_MINES: int = 100

# Presety poziomów trudności: nazwa -> (wiersze, kolumny, liczba_min)
DIFFICULTIES: Dict[str, Tuple[int, int, int]] = {
    "Łatwy (9x9, 10 min)": (9, 9, 10),
    "Średni (16x16, 40 min)": (16, 16, 40),
    "Trudny (16x30, 99 min)": (16, 30, 99),
}

# Kolory klasycznego Sapera (styl Windows 95/XP)
COLOR_BG = (192, 192, 192)
COLOR_BORDER_LIGHT = (255, 255, 255)
COLOR_BORDER_DARK = (128, 128, 128)
COLOR_GRID_LINE = (128, 128, 128)
COLOR_LED_BG = (0, 0, 0)
COLOR_LED_TEXT = (255, 0, 0)
COLOR_MINE_HIT_BG = (255, 0, 0)
COLOR_TEXT_DARK = (20, 20, 20)

# Kolory cyfr 1-8
NUMBER_COLORS: Dict[int, Tuple[int, int, int]] = {
    1: (0, 0, 255),      # Niebieski
    2: (0, 128, 0),      # Zielony
    3: (255, 0, 0),      # Czerwony
    4: (0, 0, 128),      # Granatowy
    5: (128, 0, 0),      # Bordowy
    6: (0, 128, 128),    # Turkusowy
    7: (0, 0, 0),        # Czarny
    8: (128, 128, 128),  # Szary
}


DEFAULT_REWARDS = {
    "win": 1.0,       # wygrana (odkrycie wszystkich bezpiecznych pól)
    "loss": -1.0,     # trafienie na minę
    "safe": 0.3,      # odkrycie bezpiecznego pola
    "invalid": -0.5,  # kliknięcie nielegalnego pola (testy bez maskowania)
    "flag": -0.05,    # postawienie/zdjęcie flagi (tylko gdy allow_flags=True)
}


SEEDS: list[int] = [17, 42, 99]
