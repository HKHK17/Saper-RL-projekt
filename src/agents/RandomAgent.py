from typing import Optional
import numpy as np

from .BaseAgent import BaseAgent


class RandomAgent(BaseAgent):
    """Agent wykonujący losowe ruchy (baseline dla eksperymentów RL)."""

    def __init__(
        self,
        name: str = "RandomAgent",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(name=name)
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """Resetuje stan wewnętrzny agenta przed nowym epizodem."""
        pass

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
    ) -> int:
        """Wybiera losową akcję (z uwzględnieniem maski, jeśli została podana)."""
        if action_mask is not None:
            valid_actions = np.flatnonzero(action_mask)
            if len(valid_actions) == 0:
                raise ValueError("Brak legalnych akcji w przekazanej masce action_mask.")
            return int(self._rng.choice(valid_actions))

        return int(self._rng.integers(0, obs.size))
