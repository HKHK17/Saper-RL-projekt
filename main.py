"""Punkt uruchomieniowy gry Saper (tryb ręczny z interfejsem Pygame)."""

from ui_pygame import MinesweeperUI


def main():
    """Inicjalizuje i uruchamia okno gry Saper."""
    ui = MinesweeperUI()
    ui.run()


if __name__ == "__main__":
    main()
