"""Interfejs graficzny (Pygame) odwzorowujący klasycznego Sapera."""

from typing import Tuple
import pygame

from config import (
    COLOR_BG,
    COLOR_BORDER_DARK,
    COLOR_BORDER_LIGHT,
    COLOR_GRID_LINE,
    COLOR_LED_BG,
    COLOR_LED_TEXT,
    COLOR_MINE_HIT_BG,
    COLOR_TEXT_DARK,
    DIFFICULTIES,
    NUMBER_COLORS,
)
from game_logic import MinesweeperGame


class MinesweeperUI:
    """Okno gry Saper w Pygame ze skalowalną planszą i klasycznym układem."""

    PADDING = 12
    TOP_BAR_HEIGHT = 36
    HEADER_HEIGHT = 52
    MAX_BOARD_WIDTH = 1050
    MAX_BOARD_HEIGHT = 650

    def __init__(self, initial_difficulty: str = "Średni (16x16, 40 min)") -> None:
        """Inicjalizuje Pygame oraz domyślny poziom trudności."""
        pygame.init()
        pygame.display.set_caption("Saper RL - Środowisko gry")

        self.difficulty_names = list(DIFFICULTIES.keys())
        self.diff_index = (
            self.difficulty_names.index(initial_difficulty)
            if initial_difficulty in self.difficulty_names
            else 0
        )

        self.game: MinesweeperGame
        self.cell_size: int = 30
        self.screen: pygame.Surface
        self.reset_rect = pygame.Rect(0, 0, 0, 0)
        self.diff_rect = pygame.Rect(0, 0, 0, 0)
        self.board_origin = (0, 0)

        self._load_difficulty(self.diff_index)

    def _load_difficulty(self, index: int) -> None:
        """Tworzy nową instancję gry dla wybranego poziomu i skaluje okno."""
        name = self.difficulty_names[index]
        rows, cols, mines = DIFFICULTIES[name]
        self.game = MinesweeperGame(rows=rows, cols=cols, num_mines=mines)

        # Automatyczne dopasowanie rozmiaru kafelka do wymiarów planszy
        max_w = self.MAX_BOARD_WIDTH // cols
        max_h = self.MAX_BOARD_HEIGHT // rows
        self.cell_size = max(18, min(32, max_w, max_h))

        board_w = cols * self.cell_size
        board_h = rows * self.cell_size

        win_w = max(320, board_w + 2 * self.PADDING)
        win_h = (
            self.TOP_BAR_HEIGHT
            + self.HEADER_HEIGHT
            + board_h
            + 4 * self.PADDING
        )

        self.screen = pygame.display.set_mode((win_w, win_h))

        # Czcionki dopasowane do skali
        self.font_ui = pygame.font.SysFont("arial", 15, bold=True)
        self.font_led = pygame.font.SysFont("consolas", 28, bold=True)
        self.font_cell = pygame.font.SysFont("arial", int(self.cell_size * 0.65), bold=True)

        # Pozycja planszy (wyśrodkowana w poziomie przy małych planszach)
        board_x = (win_w - board_w) // 2
        board_y = self.TOP_BAR_HEIGHT + self.HEADER_HEIGHT + 3 * self.PADDING
        self.board_origin = (board_x, board_y)

    def _draw_bevel_rect(
        self, rect: pygame.Rect, raised: bool = True, border: int = 3
    ) -> None:
        """Rysuje klasyczny prostokąt 3D (wypukły lub wklęsły)."""
        top_left = COLOR_BORDER_LIGHT if raised else COLOR_BORDER_DARK
        bottom_right = COLOR_BORDER_DARK if raised else COLOR_BORDER_LIGHT

        pygame.draw.rect(self.screen, COLOR_BG, rect)
        for i in range(border):
            pygame.draw.line(
                self.screen, top_left,
                (rect.left + i, rect.top + i),
                (rect.right - 1 - i, rect.top + i),
            )
            pygame.draw.line(
                self.screen, top_left,
                (rect.left + i, rect.top + i),
                (rect.left + i, rect.bottom - 1 - i),
            )
            pygame.draw.line(
                self.screen, bottom_right,
                (rect.left + i, rect.bottom - 1 - i),
                (rect.right - 1 - i, rect.bottom - 1 - i),
            )
            pygame.draw.line(
                self.screen, bottom_right,
                (rect.right - 1 - i, rect.top + i),
                (rect.right - 1 - i, rect.bottom - 1 - i),
            )

    def _draw_led_counter(self, x: int, y: int, value: int, label: str) -> None:
        """Rysuje czerwony licznik LED (3 cyfry) z krótką etykietą."""
        rect = pygame.Rect(x, y, 64, 34)
        pygame.draw.rect(self.screen, COLOR_LED_BG, rect)
        pygame.draw.rect(self.screen, COLOR_BORDER_DARK, rect, 2)

        clamped = max(-99, min(999, value))
        text_str = f"{clamped:03d}" if clamped >= 0 else f"-{abs(clamped):02d}"
        surf = self.font_led.render(text_str, True, COLOR_LED_TEXT)
        self.screen.blit(surf, surf.get_rect(center=rect.center))

        # Dyskretna etykieta pod licznikiem nie pojawią się poza panelem,
        # więc umieszczamy ją w tytule paska górnego lub przy liczniku
        lbl_surf = pygame.font.SysFont("arial", 10, bold=True).render(
            label, True, COLOR_TEXT_DARK
        )
        self.screen.blit(lbl_surf, (rect.centerx - lbl_surf.get_width() // 2, rect.bottom + 1))

    def _draw_smiley(self, rect: pygame.Rect) -> None:
        """Rysuje przycisk resetu z klasyczną żółtą buźką."""
        self._draw_bevel_rect(rect, raised=True, border=2)
        cx, cy = rect.center
        radius = rect.width // 2 - 5

        # Głowa
        pygame.draw.circle(self.screen, (255, 255, 0), (cx, cy), radius)
        pygame.draw.circle(self.screen, (0, 0, 0), (cx, cy), radius, 1)

        if self.game.game_over and not self.game.won:
            # Przegrana: oczy X i smutna mina
            for dx in (-4, 4):
                pygame.draw.line(self.screen, (0, 0, 0), (cx + dx - 2, cy - 4), (cx + dx + 2, cy), 1)
                pygame.draw.line(self.screen, (0, 0, 0), (cx + dx + 2, cy - 4), (cx + dx - 2, cy), 1)
            pygame.draw.arc(self.screen, (0, 0, 0), (cx - 5, cy + 3, 10, 6), 0.2, 2.9, 1)
        elif self.game.won:
            # Wygrana: okulary przeciwsłoneczne i uśmiech
            pygame.draw.rect(self.screen, (0, 0, 0), (cx - 7, cy - 4, 6, 4))
            pygame.draw.rect(self.screen, (0, 0, 0), (cx + 1, cy - 4, 6, 4))
            pygame.draw.line(self.screen, (0, 0, 0), (cx - 1, cy - 3), (cx + 1, cy - 3), 1)
            pygame.draw.arc(self.screen, (0, 0, 0), (cx - 5, cy, 10, 7), 3.4, 6.0, 1)
        else:
            # Normalna gra: uśmiech
            pygame.draw.circle(self.screen, (0, 0, 0), (cx - 4, cy - 3), 2)
            pygame.draw.circle(self.screen, (0, 0, 0), (cx + 4, cy - 3), 2)
            pygame.draw.arc(self.screen, (0, 0, 0), (cx - 5, cy, 10, 7), 3.4, 6.0, 1)

    def _draw_flag(self, rect: pygame.Rect) -> None:
        """Rysuje ikonę czerwonej flagi wewnątrz kafelka."""
        cx, cy = rect.center
        s = max(4, rect.width // 4)
        # Maszt i podstawa
        pygame.draw.line(self.screen, (0, 0, 0), (cx, cy - s), (cx, cy + s), 2)
        pygame.draw.line(self.screen, (0, 0, 0), (cx - s, cy + s), (cx + s, cy + s), 2)
        # Czerwony trójkąt flagi
        pts = [(cx, cy - s), (cx - s - 2, cy - s // 2), (cx, cy)]
        pygame.draw.polygon(self.screen, (220, 0, 0), pts)

    def _draw_question_mark(self, rect: pygame.Rect) -> None:
        """Rysuje czarny znak zapytania '?' na zakrytym kafelku."""
        surf = self.font_cell.render("?", True, (0, 0, 0))
        self.screen.blit(surf, surf.get_rect(center=rect.center))
    
    def _draw_mine(self, rect: pygame.Rect) -> None:
        """Rysuje ikonę miny wewnątrz kafelka."""
        cx, cy = rect.center
        r = max(4, rect.width // 4)
        pygame.draw.circle(self.screen, (0, 0, 0), (cx, cy), r)
        pygame.draw.line(self.screen, (0, 0, 0), (cx - r - 2, cy), (cx + r + 2, cy), 2)
        pygame.draw.line(self.screen, (0, 0, 0), (cx, cy - r - 2), (cx, cy + r + 2), 2)
        pygame.draw.circle(self.screen, (255, 255, 255), (cx - r // 3, cy - r // 3), max(1, r // 3))

    def draw(self) -> None:
        """Renderuje pełny stan interfejsu (pasek trudności, nagłówek, planszę)."""
        self.screen.fill(COLOR_BG)
        win_w = self.screen.get_width()

        # 1. Górny pasek z przyciskiem poziomu trudności
        diff_label = f"Poziom: {self.difficulty_names[self.diff_index]}  (kliknij, aby zmienić)"
        self.diff_rect = pygame.Rect(self.PADDING, self.PADDING, win_w - 2 * self.PADDING, self.TOP_BAR_HEIGHT - 4)
        self._draw_bevel_rect(self.diff_rect, raised=True, border=2)
        txt = self.font_ui.render(diff_label, True, COLOR_TEXT_DARK)
        self.screen.blit(txt, txt.get_rect(center=self.diff_rect.center))

        # 2. Panel nagłówka (licznik pozostałych min, buźka resetu, licznik flag)
        header_y = self.TOP_BAR_HEIGHT + 2 * self.PADDING
        header_rect = pygame.Rect(self.PADDING, header_y, win_w - 2 * self.PADDING, self.HEADER_HEIGHT)
        self._draw_bevel_rect(header_rect, raised=False, border=3)

        self._draw_led_counter(header_rect.left + 10, header_rect.top + 5, self.game.remaining_mines, "MINY")
        self._draw_led_counter(header_rect.right - 74, header_rect.top + 5, self.game.flagged_count, "FLAGI")

        self.reset_rect = pygame.Rect(header_rect.centerx - 18, header_rect.centery - 18, 36, 36)
        self._draw_smiley(self.reset_rect)

        # 3. Plansza gry
        bx, by = self.board_origin
        board_w = self.game.cols * self.cell_size
        board_h = self.game.rows * self.cell_size
        board_frame = pygame.Rect(bx - 3, by - 3, board_w + 6, board_h + 6)
        self._draw_bevel_rect(board_frame, raised=False, border=3)

        for r in range(self.game.rows):
            for c in range(self.game.cols):
                cell_rect = pygame.Rect(
                    bx + c * self.cell_size,
                    by + r * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                )

                is_revealed = self.game.revealed[r, c]
                is_mine = self.game.mines[r, c]
                is_flagged = self.game.flagged[r, c]

                # Po przegranej odsłoń wszystkie miny na podglądzie
                show_mine_on_loss = self.game.game_over and not self.game.won and is_mine

                if is_revealed or show_mine_on_loss:
                    bg = COLOR_MINE_HIT_BG if self.game.detonated_cell == (r, c) else COLOR_BG
                    pygame.draw.rect(self.screen, bg, cell_rect)
                    pygame.draw.rect(self.screen, COLOR_GRID_LINE, cell_rect, 1)

                    if is_mine:
                        self._draw_mine(cell_rect)
                    else:
                        count = int(self.game.adjacent_counts[r, c])
                        if count > 0:
                            num_surf = self.font_cell.render(str(count), True, NUMBER_COLORS[count])
                            self.screen.blit(num_surf, num_surf.get_rect(center=cell_rect.center))
                else:
                    self._draw_bevel_rect(cell_rect, raised=True, border=2)
                    if is_flagged:
                        self._draw_flag(cell_rect)
                    elif self.game.question_marks[r, c]:
                        self._draw_question_mark(cell_rect)

        pygame.display.flip()

    def _pixel_to_cell(self, pos: Tuple[int, int]) -> Tuple[int, int] | None:
        """Konwertuje współrzędne kliknięcia myszą na (row, col) planszy."""
        bx, by = self.board_origin
        x, y = pos
        col = (x - bx) // self.cell_size
        row = (y - by) // self.cell_size
        if 0 <= row < self.game.rows and 0 <= col < self.game.cols:
            return int(row), int(col)
        return None

    def run(self) -> None:
        """Uruchamia główną pętlę zdarzeń Pygame dla gry ręcznej."""
        clock = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Lewy przycisk myszy
                        if self.reset_rect.collidepoint(event.pos):
                            self.game.reset()
                        elif self.diff_rect.collidepoint(event.pos):
                            self.diff_index = (self.diff_index + 1) % len(self.difficulty_names)
                            self._load_difficulty(self.diff_index)
                        else:
                            cell = self._pixel_to_cell(event.pos)
                            if cell is not None:
                                self.game.reveal(*cell)
                    elif event.button == 3:  # Prawy przycisk myszy (flaga -> ? -> brak)
                        cell = self._pixel_to_cell(event.pos)
                        if cell is not None:
                            self.game.cycle_mark(*cell)

            self.draw()
            clock.tick(30)

        pygame.quit()
