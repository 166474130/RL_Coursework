
from pathlib import Path
from types import SimpleNamespace
import sys

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# ==================================================
# 1. Project paths
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cleanrl"))

from scripts.train_delay import QNetwork
from src.delay_aware import DelayAwareWrapper

RUNS_DIR = ROOT / "cleanrl" / "runs"
RAW_DIR = ROOT / "results" / "raw"
RESULTS_DIR = ROOT / "results" / "processed"
FIGURES_DIR = ROOT / "figures"

RAW_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Experiment settings
# ==================================================

GROUP = "fixed"
TRAINING_SEED = 1

DELAYS = list(range(9))
MAX_DELAY = 8

N_EPISODES = 100
EVAL_SEED = 10000

MODEL_PATH = (
    RUNS_DIR
    / "CartPole-v1__pilot_fixed__1__1796925534"
    / "pilot_fixed.cleanrl_model"
)

results = []


# ==================================================
# 3. Load trained model
# ==================================================

env = DelayAwareWrapper(
    gym.make("CartPole-v1"),
    delays=(3,),
    max_delay=MAX_DELAY
)

network_env = SimpleNamespace(
    single_observation_space=env.observation_space,
    single_action_space=env.action_space
)

model = QNetwork(network_env)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

env.close()

print(f"Model loaded: {MODEL_PATH}")
print("Evaluation policy: Greedy")
print("Exploration rate: 0")


# ==================================================
# 4. Evaluate across different delays
# ==================================================

for delay in DELAYS:

    env = DelayAwareWrapper(
        gym.make("CartPole-v1"),
        delays=(delay,),
        max_delay=MAX_DELAY
    )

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
            "group": GROUP,
            "training_seed": TRAINING_SEED,
            "evaluation_seed": EVAL_SEED + episode,
            "episode": episode,
            "delay_steps": delay,
            "delay_ms": delay * 20,
            "return": total_reward,
            "success": int(total_reward >= 500)
        })

    env.close()

    print(
        f"Delay {delay} ({delay * 20} ms): "
        f"Mean = {np.mean(returns):.2f}, "
        f"Success = "
        f"{np.mean(np.array(returns) >= 500):.2%}"
    )


# ==================================================
# 5. Save evaluation results
# ==================================================

df = pd.DataFrame(results)

df.to_csv(
    RAW_DIR / f"pilot_{GROUP}_evaluation.csv",
    index=False
)

summary = df.groupby("delay_steps").agg(
    mean_return=("return", "mean"),
    episode_sd=("return", "std"),
    success_rate=("success", "mean")
).reset_index()

summary["delay_ms"] = (
    summary["delay_steps"] * 20
)

summary.to_csv(
    RESULTS_DIR / f"pilot_{GROUP}_summary.csv",
    index=False
)

print("\n========== EVALUATION RESULTS ==========")

print(summary.round(4).to_string(index=False))


# ==================================================
# 6. Load original DQN baseline
# ==================================================

baseline = pd.read_csv(
    RESULTS_DIR / "delay_seed_summary.csv"
)

baseline = baseline[
    baseline["training_seed"] == TRAINING_SEED
].sort_values("delay_steps")

baseline["delay_ms"] = (
    baseline["delay_steps"] * 20
)


# ==================================================
# 7. Compare mean episodic return
# ==================================================

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    baseline["delay_ms"],
    baseline["mean_return"],
    marker="o",
    linestyle="--",
    label="Original DQN (Seed 1)"
)

ax.plot(
    summary["delay_ms"],
    summary["mean_return"],
    marker="s",
    linewidth=2,
    label="Delay-aware DQN (Fixed, Seed 1)"
)

ax.axvline(
    60,
    linestyle=":",
    color="gray",
    label="Training delay"
)

ax.set_xlabel("Action execution delay (ms)")
ax.set_ylabel("Mean episodic return")

ax.set_xticks(range(0, 161, 20))
ax.set_ylim(0, 550)

ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / f"pilot_{GROUP}_comparison.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / f"pilot_{GROUP}_comparison.png",
    dpi=300,
    bbox_inches="tight"
)


# ==================================================
# 8. Compare success rates
# ==================================================

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    baseline["delay_ms"],
    baseline["success_rate"] * 100,
    marker="o",
    linestyle="--",
    label="Original DQN (Seed 1)"
)

ax.plot(
    summary["delay_ms"],
    summary["success_rate"] * 100,
    marker="s",
    linewidth=2,
    label="Delay-aware DQN (Fixed, Seed 1)"
)

ax.axvline(
    60,
    linestyle=":",
    color="gray",
    label="Training delay"
)

ax.set_xlabel("Action execution delay (ms)")
ax.set_ylabel("Success rate (%)")

ax.set_xticks(range(0, 161, 20))
ax.set_ylim(0, 105)

ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / f"pilot_{GROUP}_success.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / f"pilot_{GROUP}_success.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nEvaluation completed successfully.")

plt.show()
