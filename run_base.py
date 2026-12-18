import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from config import DIFFICULTIES, SEEDS
from environment import MinesweeperEnv
from agents.RandomAgent import RandomAgent
from agents.HeuristicAgent import ProbabilisticHeuristicAgent


# USTAWIENIA EKSPERYMENTU
NUMBER_OF_EPISODES: int = 100
USE_MASK: bool = False
ALLOW_FLAGS: bool = True
RESULTS_DIR: Path = Path("results")

SELECTED_DIFFICULTIES: Tuple[str, ...] = (
    "Łatwy (9x9, 10 min)",
    "Średni (16x16, 40 min)",
    "Trudny (16x30, 99 min)",
)

EXPERIMENT_DIFFICULTIES: Dict[str, Tuple[int, int, int]] = {
    name: DIFFICULTIES[name] for name in SELECTED_DIFFICULTIES
}

CSV_FIELDS: List[str] = [
    "difficulty",
    "agent_label",
    "seed",
    "use_mask",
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

NUMERIC_METRICS: Tuple[str, ...] = (
    "won",
    "revealed_safe_cells",
    "total_safe_cells",
    "revealed_after_first_move",
    "agent_revealed_pct",
    "num_steps",
    "total_reward",
    "truncated",
    "invalid_moves",
)


def make_env(rows: int, cols: int, mines: int) -> MinesweeperEnv:
    """Tworzy środowisko Sapera z włączonym flagowaniem."""
    return MinesweeperEnv(
        rows=rows,
        columns=cols,
        num_mines=mines,
        allow_flags=ALLOW_FLAGS,
    )


def make_agents(num_mines: int, seed: int) -> List[Tuple[str, object]]:
    """Tworzy obu agentów z przekazanym ziarnem losowości."""
    return [
        ("RandomAgent", RandomAgent(seed=seed)),
        (
            "ProbabilisticHeuristicAgent",
            ProbabilisticHeuristicAgent(num_mines=num_mines, seed=seed),
        ),
    ]


def _build_csv_path(
    output_dir: Path,
    agent_label: str,
    rows: int,
    cols: int,
    mines: int,
    seed: int,
) -> Path:
    filename = f"{agent_label}_{rows}x{cols}_{mines}m_seed_{seed}.csv"
    return output_dir / filename


def _is_invalid_action(env: MinesweeperEnv, action: int) -> bool:
    """Sprawdza wyłącznie do metryk, czy akcja jest nielegalna."""
    mask = env.action_masks()
    return not (0 <= action < env.action_space.n) or not bool(mask[action])


def _run_episodes_to_csv(
    env: MinesweeperEnv,
    agent: object,
    agent_label: str,
    difficulty_name: str,
    seed: int,
    num_episodes: int,
    csv_path: Path,
) -> None:
    """Uruchamia serię epizodów dla jednego agenta, planszy i ziarna, zapisując CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open(mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for episode in range(1, num_episodes + 1):
            # Ziarno inicjalizowane tylko w pierwszym epizodzie
            if episode == 1:
                obs, info = env.reset(seed=seed)
            else:
                obs, info = env.reset()

            agent.reset()
            total_reward = 0.0
            invalid_moves = 0
            done = False
            truncated = False

            while not done:
                action_mask = env.action_masks() if USE_MASK else None
                action = int(agent.select_action(obs, action_mask=action_mask))

                if _is_invalid_action(env, action):
                    invalid_moves += 1

                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated

            writer.writerow(
                {
                    "difficulty": difficulty_name,
                    "agent_label": agent_label,
                    "seed": seed,
                    "use_mask": USE_MASK,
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


def run_agents_for_seed(
    seed: int,
    num_episodes: int = NUMBER_OF_EPISODES,
    output_dir: Path = RESULTS_DIR,
) -> List[Path]:
    """Uruchamia obu agentów dla jednego ziarna na 3 rozmiarach plansz i zapisuje osobne CSV."""
    saved_files: List[Path] = []

    for difficulty_name, (rows, cols, mines) in EXPERIMENT_DIFFICULTIES.items():
        agents = make_agents(num_mines=mines, seed=seed)

        for agent_label, agent in agents:
            env = make_env(rows=rows, cols=cols, mines=mines)
            csv_path = _build_csv_path(
                output_dir=output_dir,
                agent_label=agent_label,
                rows=rows,
                cols=cols,
                mines=mines,
                seed=seed,
            )

            print(
                f"Start: {agent_label} | {difficulty_name} | seed={seed} | epizody={num_episodes}"
            )
            _run_episodes_to_csv(
                env=env,
                agent=agent,
                agent_label=agent_label,
                difficulty_name=difficulty_name,
                seed=seed,
                num_episodes=num_episodes,
                csv_path=csv_path,
            )
            saved_files.append(csv_path)

    return saved_files


def _parse_numeric(value: str) -> float:
    """Konwertuje wartości liczbowe oraz bool ('True'/'False') z CSV na float."""
    text = value.strip().lower()
    if text == "true":
        return 1.0
    if text == "false":
        return 0.0
    return float(text)


def summarize_results_from_csv(
    results_dir: Path = RESULTS_DIR,
) -> Dict[Tuple[str, str], Dict[str, Tuple[float, float]]]:
    """Wczytuje pliki CSV i liczy średnią z ziaren losowości dla każdej planszy i agenta.

    Najpierw uśrednia epizody w obrębie każdego ziarna, a potem liczy średnią
    (oraz odchylenie standardowe) z wartości uzyskanych dla poszczególnych ziaren.
    """
    csv_files = sorted(results_dir.glob("*.csv"))
    if not csv_files:
        print(f"Brak plików CSV w katalogu: {results_dir}")
        return {}

    # Grupowanie: (difficulty, agent_label, seed) -> lista wartości dla metryk
    by_seed: Dict[Tuple[str, str, int], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for csv_path in csv_files:
        with csv_path.open(mode="r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                key = (row["difficulty"], row["agent_label"], int(row["seed"]))
                for metric in NUMERIC_METRICS:
                    by_seed[key][metric].append(_parse_numeric(row[metric]))

    # Średnia z epizodów dla każdego ziarna osobno
    per_board_agent: Dict[Tuple[str, str], Dict[int, Dict[str, float]]] = defaultdict(dict)
    for (difficulty, agent_label, seed), metrics_map in by_seed.items():
        per_board_agent[(difficulty, agent_label)][seed] = {
            metric: float(np.mean(values)) for metric, values in metrics_map.items()
        }

    # Średnia z ziaren (oraz std między ziarnami) i wypisanie wyników
    summary: Dict[Tuple[str, str], Dict[str, Tuple[float, float]]] = {}
    difficulty_order = {name: i for i, name in enumerate(SELECTED_DIFFICULTIES)}
    sorted_keys = sorted(
        per_board_agent.keys(),
        key=lambda item: (difficulty_order.get(item[0], 999), item[1]),
    )

    print("\n=== PODSUMOWANIE (średnia ± std między ziarnami) ===")
    current_difficulty = None

    for difficulty, agent_label in sorted_keys:
        if difficulty != current_difficulty:
            current_difficulty = difficulty
            print(f"\n[{difficulty}]")

        seed_dict = per_board_agent[(difficulty, agent_label)]
        seeds_used = sorted(seed_dict.keys())
        agent_summary: Dict[str, Tuple[float, float]] = {}

        for metric in NUMERIC_METRICS:
            seed_means = [seed_dict[s][metric] for s in seeds_used]
            agent_summary[metric] = (float(np.mean(seed_means)), float(np.std(seed_means)))

        summary[(difficulty, agent_label)] = agent_summary

        won_m, won_s = agent_summary["won"]
        trunc_m, trunc_s = agent_summary["truncated"]
        pct_m, pct_s = agent_summary["agent_revealed_pct"]
        steps_m, steps_s = agent_summary["num_steps"]
        rew_m, rew_s = agent_summary["total_reward"]
        inv_m, inv_s = agent_summary["invalid_moves"]
        safe_m, _ = agent_summary["revealed_safe_cells"]
        total_safe_m, _ = agent_summary["total_safe_cells"]
        first_m, _ = agent_summary["revealed_after_first_move"]

        print(
            f"  {agent_label} (ziarna: {seeds_used}):\n"
            f"    win_rate:                 {won_m * 100:.2f}% ± {won_s * 100:.2f}%\n"
            f"    truncated_rate:           {trunc_m * 100:.2f}% ± {trunc_s * 100:.2f}%\n"
            f"    agent_revealed_pct:       {pct_m:.2f}% ± {pct_s:.2f}%\n"
            f"    revealed_safe_cells:      {safe_m:.2f} / {total_safe_m:.0f}\n"
            f"    revealed_after_first_move:{first_m:.2f}\n"
            f"    num_steps:                {steps_m:.2f} ± {steps_s:.2f}\n"
            f"    total_reward:             {rew_m:.4f} ± {rew_s:.4f}\n"
            f"    invalid_moves:            {inv_m:.2f} ± {inv_s:.2f}"
        )

    return summary


if __name__ == "__main__":
    # Wywołanie 3 razy — po jednym razie dla każdego ziarna z SEEDS
    for seed in SEEDS:
        run_agents_for_seed(seed=seed)

    # Wczytanie zapisanych CSV i wypisanie średnich z 3 ziaren dla każdej planszy
    summarize_results_from_csv(RESULTS_DIR)
