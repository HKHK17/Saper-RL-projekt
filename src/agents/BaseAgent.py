from typing import Optional
import numpy as np


class BaseAgent:

    def __init__(self, name: str = "Agent") -> None:
        self.name: str = name

    def reset(self) -> None:
        pass

    def select_action(self, obs: np.ndarray,
        # eksperymenty zwiazane z maskowaniem akcji
        action_mask: Optional[np.ndarray] = None,) -> int:
        pass
