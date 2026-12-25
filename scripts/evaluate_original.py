from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cleanrl"))

from cleanrl.dqn import QNetwork
from src.action_delay import ActionDelayWrapper

RUNS_DIR = ROOT / "cleanrl" / "runs"
RAW_DIR = ROOT / "results" / "raw"
PROCESSED_DIR = ROOT / "results" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_SEEDS = range(11, 21)
EVALUATION_SEEDS = range(20000, 20100)
DELAYS = range(9)

device = torch.device("cpu")
records = []

# Check that every training seed has exactly one model.
models = {}

for seed in TRAINING_SEEDS:
    paths = list(RUNS_DIR.glob(
        f"CartPole-v1__main_original__{seed}__*/"
        "main_original.cleanrl_model"
    ))

    assert len(paths) == 1, (
        f"Expected one model for seed {seed}, "
        f"found {len(paths)}"
    )

    models[seed] = paths[0]

# Create the original four-input DQN architecture.
network_env = gym.vector.SyncVectorEnv([
    lambda: gym.make("CartPole-v1")
])

network = QNetwork(network_env).to(device)
network_env.close()

# Evaluate every model.
for seed, model_path in models.items():

    network.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    network.eval()

    for delay in DELAYS:

        env = ActionDelayWrapper(
            gym.make("CartPole-v1"),
            delay
        )

        returns = []

        for eval_seed in EVALUATION_SEEDS:

            obs, info = env.reset(seed=eval_seed)
            episode_return = 0.0

            while True:

                with torch.inference_mode():
                    obs_tensor = torch.as_tensor(
                        obs,
                        dtype=torch.float32,
                        device=device
                    ).unsqueeze(0)

                    action = int(
                        network(obs_tensor)
                        .argmax(dim=1)
                        .item()
                    )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                episode_return += reward

                if terminated or truncated:
                    break

            returns.append(episode_return)

            records.append({
                "group": "original",
                "training_seed": seed,
                "delay_steps": delay,
                "delay_ms": delay * 20,
                "eval_seed": eval_seed,
                "episode_return": episode_return,
                "success": int(episode_return >= 500)
            })

        env.close()

        print(
            f"Seed {seed} | "
            f"Delay {delay * 20:3d} ms | "
            f"Return {np.mean(returns):.2f}"
        )

    # Save progress after every trained model.
    pd.DataFrame(records).to_csv(
        RAW_DIR / "original_evaluation_episodes.csv",
        index=False
    )

# Validate the final evaluation dataset.
df = pd.DataFrame(records)

assert len(df) == 9000

assert not df.duplicated(
    subset=[
        "training_seed",
        "delay_steps",
        "eval_seed"
    ]
).any()

assert df["episode_return"].between(0, 500).all()

# Calculate statistics for each trained model.
seed_summary = (
    df.groupby([
        "group",
        "training_seed",
        "delay_steps",
        "delay_ms"
    ])
    .agg(
        mean_return=("episode_return", "mean"),
        episode_sd=("episode_return", "std"),
        success_rate=("success", "mean")
    )
    .reset_index()
)

seed_summary.to_csv(
    PROCESSED_DIR / "original_seed_summary.csv",
    index=False
)

# Calculate statistics across independent training seeds.
delay_summary = (
    seed_summary.groupby([
        "group",
        "delay_steps",
        "delay_ms"
    ])
    .agg(
        mean_return=("mean_return", "mean"),
        std_return=("mean_return", "std"),
        mean_success_rate=("success_rate", "mean"),
        std_success_rate=("success_rate", "std"),
        n_seeds=("training_seed", "nunique")
    )
    .reset_index()
)

delay_summary.to_csv(
    PROCESSED_DIR / "original_delay_summary.csv",
    index=False
)

# Calculate the same unseen-delay endpoint.
generalisation = (
    seed_summary[
        seed_summary["delay_steps"].isin([6, 7, 8])
    ]
    .groupby(["group", "training_seed"])
    .agg(
        unseen_mean_return=("mean_return", "mean"),
        unseen_success_rate=("success_rate", "mean")
    )
    .reset_index()
)

generalisation.to_csv(
    PROCESSED_DIR / "original_generalisation_by_seed.csv",
    index=False
)

print("\n========== ORIGINAL DQN RESULTS ==========")
print(delay_summary.to_string(index=False))

print("\n========== UNSEEN DELAY GENERALISATION ==========")
print(
    generalisation[
        ["unseen_mean_return", "unseen_success_rate"]
    ].agg(["mean", "std"])
)

print("\nTotal evaluation episodes:", len(df))
print("Original DQN evaluation completed successfully.")