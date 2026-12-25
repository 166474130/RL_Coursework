from pathlib import Path
from types import SimpleNamespace
import sys

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "cleanrl"))

from cleanrl.dqn import QNetwork

RUNS_DIR = ROOT / "cleanrl" / "runs"
RESULTS_DIR = ROOT / "results" / "processed"

SEEDS = [1, 2, 3]
N_EPISODES = 100
EVAL_SEED = 10000

results = []

env = gym.make("CartPole-v1")

network_env = SimpleNamespace(
    single_observation_space=env.observation_space,
    single_action_space=env.action_space
)

for seed in SEEDS:

    model_paths = list(
        RUNS_DIR.glob(
            f"CartPole-v1__baseline__{seed}__*/baseline.cleanrl_model"
        )
    )

    if len(model_paths) != 1:
        raise RuntimeError(f"Check model files for seed {seed}")

    model = QNetwork(network_env)

    model.load_state_dict(
        torch.load(
            model_paths[0],
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    returns = []

    for episode in range(N_EPISODES):

        obs, _ = env.reset(seed=EVAL_SEED + episode)

        done = False
        total_reward = 0.0

        while not done:

            with torch.no_grad():
                state = torch.tensor(
                    obs, dtype=torch.float32
                ).unsqueeze(0)

                action = model(state).argmax(dim=1).item()

            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward
            done = terminated or truncated

        returns.append(total_reward)

        results.append({
            "policy": "DQN",
            "training_seed": seed,
            "evaluation_seed": EVAL_SEED + episode,
            "episode": episode,
            "return": total_reward
        })

    print(
        f"Seed {seed}: "
        f"Mean = {np.mean(returns):.2f}, "
        f"Success rate = {np.mean(np.array(returns) >= 500):.2%}"
    )


# Random policy reference

random_returns = []

for episode in range(N_EPISODES):

    obs, _ = env.reset(seed=EVAL_SEED + episode)
    env.action_space.seed(EVAL_SEED + episode)

    done = False
    total_reward = 0.0

    while not done:

        action = env.action_space.sample()

        obs, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward
        done = terminated or truncated

    random_returns.append(total_reward)

    results.append({
        "policy": "Random",
        "training_seed": -1,
        "evaluation_seed": EVAL_SEED + episode,
        "episode": episode,
        "return": total_reward
    })

env.close()

df = pd.DataFrame(results)

df.to_csv(
    RESULTS_DIR / "baseline_evaluation.csv",
    index=False
)

dqn_results = df[df["policy"] == "DQN"]

seed_means = dqn_results.groupby(
    "training_seed"
)["return"].mean()

print("\n========== GREEDY EVALUATION ==========")

print(f"DQN Mean: {seed_means.mean():.2f}")
print(f"DQN SD: {seed_means.std(ddof=1):.2f}")
print(f"Random policy mean: {np.mean(random_returns):.2f}")

print("\nEvaluation completed.")