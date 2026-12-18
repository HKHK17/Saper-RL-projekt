import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from agents.RLAgent import RLAgent
from config import DIFFICULTIES, SEEDS
from environment import MinesweeperEnv
from run_base import summarize_results_from_csv


# DOMYŚLNE USTAWIENIA EKSPERYMENTU
DEFAULT_DIFFICULTY: str = "Łatwy (9x9, 10 min)"
DEFAULT_ALLOW_FLAGS: bool = False
DEFAULT_TOTAL_TIMESTEPS: int = 50_000
DEFAULT_TRAIN_SEED: int = 42
DEFAULT_EVAL_EPISODES: int = 100
USE_MASK: bool = False

MODELS_DIR: Path = Path("models")
LOGS_DIR: Path = Path("logs/dqn_nomask")
RESULTS_DIR: Path = Path("results/dqn_nomask")

# HIPERPARAMETRY DQN (startowe pod ~50_000 kroków na planszy 9x9)
DQN_HYPERPARAMS: Dict[str, Any] = {
    "learning_rate": 5e-4,
    "buffer_size": 50_000,
    "learning_starts": 1_000,        # jawnie niskie, by uczenie ruszyło szybko
    "batch_size": 64,
    "tau": 1.0,
    "gamma": 0.95,
    "train_freq": 4,
    "gradient_steps": 1,
    "target_update_interval": 1_000, # częstsza aktualizacja sieci docelowej przy 50k kroków
    "exploration_fraction": 0.5,     # wygaszanie epsilon przez pierwsze 50% treningu
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.05,
    "policy_kwargs": {"net_arch": [128, 128]},
}

CSV_FIELDS: List[str] = [
    "difficulty",
    "agent_label",
    "seed",
    "use_mask",
    "allow_flags",
    "episode",
    "won",
    "revealed_safe_cells",
    "total_safe_cells",
    "revealed_after_first_move",
    "agent_revealed_pct",
    "num_steps",
    "total_reward",
    "truncated",
    "invalid_moves",
]


def _make_env(rows: int, cols: int, mines: int, allow_flags: bool) -> MinesweeperEnv:
    """Tworzy środowisko Sapera z zadaną konfiguracją."""
    return MinesweeperEnv(
        rows=rows,
        columns=cols,
        num_mines=mines,
        allow_flags=allow_flags,
    )


def _is_invalid_action(env: MinesweeperEnv, action: int) -> bool:
    """Sprawdza wyłącznie do metryk, czy wybrana akcja jest nielegalna."""
    mask = env.action_masks()
    return not (0 <= action < env.action_space.n) or not bool(mask[action])


def _evaluate_for_seed(
    agent: RLAgent,
    agent_label: str,
    difficulty_name: str,
    rows: int,
    cols: int,
    mines: int,
    allow_flags: bool,
    eval_seed: int,
    eval_episodes: int,
    csv_path: Path,
) -> None:
    """Przeprowadza ewaluację agenta dla jednego ziarna i zapisuje wyniki do CSV."""
    env = _make_env(rows=rows, cols=cols, mines=mines, allow_flags=allow_flags)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open(mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for episode in range(1, eval_episodes + 1):
            # Ziarno inicjalizowane tylko w pierwszym epizodzie
            if episode == 1:
                obs, info = env.reset(seed=eval_seed)
            else:
                obs, info = env.reset()

            agent.reset()
            total_reward = 0.0
            invalid_moves = 0
            done = False
            truncated = False

            while not done:
                action = agent.select_action(obs, action_mask=None)

                if _is_invalid_action(env, action):
                    invalid_moves += 1

                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated

            writer.writerow(
                {
                    "difficulty": difficulty_name,
                    "agent_label": agent_label,
                    "seed": eval_seed,
                    "use_mask": USE_MASK,
                    "allow_flags": allow_flags,
                    "episode": episode,
                    "won": int(info["won"]),
                    "revealed_safe_cells": int(info["revealed_safe_cells"]),
                    "total_safe_cells": int(info["total_safe_cells"]),
                    "revealed_after_first_move": int(info["revealed_after_first_move"]),
                    "agent_revealed_pct": float(info["agent_revealed_pct"]),
                    "num_steps": int(info["num_steps"]),
                    "total_reward": round(total_reward, 4),
                    "truncated": int(truncated),
                    "invalid_moves": invalid_moves,
                }
            )


def train_and_evaluate_dqn(
    difficulty_name: str = DEFAULT_DIFFICULTY,
    allow_flags: bool = DEFAULT_ALLOW_FLAGS,
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
    train_seed: int = DEFAULT_TRAIN_SEED,
    eval_episodes: int = DEFAULT_EVAL_EPISODES,
    models_dir: Path = MODELS_DIR,
    logs_dir: Path = LOGS_DIR,
    results_dir: Path = RESULTS_DIR,
    eval_seeds: List[int] = SEEDS,
) -> Tuple[Path, List[Path]]:
    """Trenuje model DQN (MlpPolicy), zapisuje go i uruchamia ewaluację na SEEDS."""
    if difficulty_name not in DIFFICULTIES:
        raise ValueError(
            f"Nieznany poziom trudności: {difficulty_name}. "
            f"Dostępne: {list(DIFFICULTIES.keys())}"
        )

    rows, cols, mines = DIFFICULTIES[difficulty_name]
    flags_tag = "flags" if allow_flags else "noflags"
    agent_label = f"DQN_nomask_{flags_tag}"
    run_name = f"dqn_nomask_{flags_tag}_{rows}x{cols}_{mines}m_seed{train_seed}"

    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Trening z logowaniem krzywej uczenia (Monitor -> *.monitor.csv)
    monitor_path = logs_dir / f"{run_name}.monitor.csv"
    base_env = _make_env(rows=rows, cols=cols, mines=mines, allow_flags=allow_flags)
    train_env = Monitor(base_env, filename=str(monitor_path))

    print(
        f"Trening: {agent_label} | {difficulty_name} | "
        f"timesteps={total_timesteps} | train_seed={train_seed}"
    )
    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        seed=train_seed,
        verbose=1,
        **DQN_HYPERPARAMS,
    )
    model.learn(total_timesteps=total_timesteps)

    model_path = models_dir / f"{run_name}.zip"
    model.save(str(model_path))
    print(f"Zapisano model: {model_path}")
    print(f"Zapisano log krzywej uczenia: {monitor_path}")

    # 2. Ewaluacja wytrenowanego modelu opakowanego w RLAgent
    loaded_model = DQN.load(str(model_path))
    agent = RLAgent(model=loaded_model, name=agent_label, deterministic=True)

    saved_csvs: List[Path] = []
    for eval_seed in eval_seeds:
        csv_path = results_dir / f"{agent_label}_{rows}x{cols}_{mines}m_seed_{eval_seed}.csv"
        print(
            f"Ewaluacja: {agent_label} | {difficulty_name} | "
            f"eval_seed={eval_seed} | epizody={eval_episodes}"
        )
        _evaluate_for_seed(
            agent=agent,
            agent_label=agent_label,
            difficulty_name=difficulty_name,
            rows=rows,
            cols=cols,
            mines=mines,
            allow_flags=allow_flags,
            eval_seed=eval_seed,
            eval_episodes=eval_episodes,
            csv_path=csv_path,
        )
        saved_csvs.append(csv_path)

    # 3. Podsumowanie w konsoli (reużycie funkcji z run_baselines.py)
    summarize_results_from_csv(results_dir)

    return model_path, saved_csvs


if __name__ == "__main__":
    train_and_evaluate_dqn(
        difficulty_name=DEFAULT_DIFFICULTY,
        allow_flags=DEFAULT_ALLOW_FLAGS,
        total_timesteps=DEFAULT_TOTAL_TIMESTEPS,
        train_seed=DEFAULT_TRAIN_SEED,
        eval_episodes=DEFAULT_EVAL_EPISODES,
    )
