from typing import Any, Optional
import numpy as np

from .BaseAgent import BaseAgent


class RLAgent(BaseAgent):
    """Wrapper dla wytrenowanych modeli Stable-Baselines3 zgodny z BaseAgent."""

    def __init__(
        self,
        model: Any,
        name: str = "RLAgent",
        deterministic: bool = True,
    ) -> None:
        super().__init__(name=name)
        self.model = model
        self.deterministic = deterministic

    def reset(self) -> None:
        """Resetuje stan wewnętrzny agenta przed nowym epizodem."""
        pass

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
    ) -> int:
        """Wybiera akcję na podstawie polityki wytrenowanego modelu SB3."""
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(np.asarray(action).item())
