
from pathlib import Path
from types import SimpleNamespace
import sys

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# ==========================================
# 1. Project paths
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cleanrl"))

from cleanrl.dqn import QNetwork
from src.action_delay import ActionDelayWrapper

RUNS_DIR = ROOT / "cleanrl" / "runs"
RAW_DIR = ROOT / "results" / "raw"
RESULTS_DIR = ROOT / "results" / "processed"
FIGURES_DIR = ROOT / "figures"

RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Experimental settings
# ==========================================

SEEDS = [1, 2, 3]
DELAYS = list(range(9))

N_EPISODES = 100
EVAL_SEED = 10000

results = []


# ==========================================
# 3. Load trained DQN models
# ==========================================

base_env = gym.make("CartPole-v1")

network_env = SimpleNamespace(
    single_observation_space=base_env.observation_space,
    single_action_space=base_env.action_space
)

models = {}

for seed in SEEDS:

    model_paths = list(
        RUNS_DIR.glob(
            f"CartPole-v1__baseline__{seed}__*/baseline.cleanrl_model"
        )
    )

    if len(model_paths) != 1:
        raise RuntimeError(
            f"Check model files for seed {seed}"
        )

    model = QNetwork(network_env)

    model.load_state_dict(
        torch.load(
            model_paths[0],
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    models[seed] = model

base_env.close()


# ==========================================
# 4. Evaluate different action delays
# ==========================================

for delay in DELAYS:

    print(f"\n===== Delay: {delay} steps =====")

    for seed in SEEDS:

        env = ActionDelayWrapper(
            gym.make("CartPole-v1"),
            delay_steps=delay
        )

        model = models[seed]
        returns = []

        for episode in range(N_EPISODES):

            obs, _ = env.reset(
                seed=EVAL_SEED + episode
            )

            done = False
            total_reward = 0.0

            while not done:

                with torch.no_grad():

                    state = torch.tensor(
                        obs,
                        dtype=torch.float32
                    ).unsqueeze(0)

                    action = model(state).argmax(
                        dim=1
                    ).item()

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward
                done = terminated or truncated

            returns.append(total_reward)

            results.append({
                "training_seed": seed,
                "evaluation_seed": EVAL_SEED + episode,
                "episode": episode,
                "delay_steps": delay,
                "delay_ms": delay * 20,
                "return": total_reward,
                "success": int(total_reward >= 500)
            })

        env.close()

        print(
            f"Seed {seed}: "
            f"Mean = {np.mean(returns):.2f}, "
            f"Success rate = "
            f"{np.mean(np.array(returns) >= 500):.2%}"
        )


# ==========================================
# 5. Save raw experimental results
# ==========================================

df = pd.DataFrame(results)

df.to_csv(
    RAW_DIR / "pilot_delay_episodes.csv",
    index=False
)


# ==========================================
# 6. Statistical analysis
# ==========================================

seed_summary = df.groupby(
    ["delay_steps", "training_seed"]
).agg(
    mean_return=("return", "mean"),
    success_rate=("success", "mean")
).reset_index()

seed_summary.to_csv(
    RESULTS_DIR / "delay_seed_summary.csv",
    index=False
)

summary = seed_summary.groupby(
    "delay_steps"
).agg(
    mean_return=("mean_return", "mean"),
    std_return=("mean_return", "std"),
    success_rate=("success_rate", "mean")
).reset_index()

summary["delay_ms"] = (
    summary["delay_steps"] * 20
)

reference = summary.loc[
    summary["delay_steps"] == 0,
    "mean_return"
].iloc[0]

summary["performance_drop_pct"] = (
    (reference - summary["mean_return"])
    / reference * 100
)

summary.to_csv(
    RESULTS_DIR / "delay_summary.csv",
    index=False
)

print("\n========== DELAY SENSITIVITY RESULTS ==========")

print(summary.round(4).to_string(index=False))

if reference != 500:
    print(
        "\nWARNING: Zero-delay performance differs "
        "from the previous baseline evaluation."
    )


# ==========================================
# 7. Generate return comparison figure
# ==========================================

fig, ax = plt.subplots(figsize=(6, 4))

ax.errorbar(
    summary["delay_ms"],
    summary["mean_return"],
    yerr=summary["std_return"],
    marker="o",
    linewidth=1.8,
    capsize=4,
    label="DQN (3 seeds)"
)

ax.axhline(
    500,
    linestyle="--",
    color="gray",
    linewidth=1,
    label="Maximum return"
)

ax.set_xlabel("Action execution delay (ms)")
ax.set_ylabel("Mean episodic return")
ax.set_xticks(summary["delay_ms"])
ax.set_ylim(0, 550)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "delay_sensitivity_return.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / "delay_sensitivity_return.png",
    dpi=300,
    bbox_inches="tight"
)


# ==========================================
# 8. Generate success rate figure
# ==========================================

fig, ax = plt.subplots(figsize=(6, 4))

ax.plot(
    summary["delay_ms"],
    summary["success_rate"] * 100,
    marker="o",
    linewidth=1.8
)

ax.set_xlabel("Action execution delay (ms)")
ax.set_ylabel("Success rate (%)")
ax.set_xticks(summary["delay_ms"])
ax.set_ylim(0, 105)

ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "delay_sensitivity_success.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / "delay_sensitivity_success.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nDelay sensitivity evaluation completed.")

plt.show()
