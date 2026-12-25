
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

from scripts.train_delay import QNetwork
from src.delay_aware import DelayAwareWrapper

RUNS_DIR = ROOT / "cleanrl" / "runs"
RAW_DIR = ROOT / "results" / "raw"
RESULTS_DIR = ROOT / "results" / "processed"
FIGURES_DIR = ROOT / "figures"

for directory in [RAW_DIR, RESULTS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Trained model paths
# ==========================================

MODEL_PATHS = {
    "Fixed": (
        RUNS_DIR
        / "CartPole-v1__pilot_fixed__1__1796925534"
        / "pilot_fixed.cleanrl_model"
    ),

    "Narrow": (
        RUNS_DIR
        / "CartPole-v1__pilot_narrow__1__1796939657"
        / "pilot_narrow.cleanrl_model"
    ),

    "Wide": (
        RUNS_DIR
        / "CartPole-v1__pilot_wide__1__1796939714"
        / "pilot_wide.cleanrl_model"
    )
}

TRAINING_SEED = 1
DELAYS = list(range(9))
MAX_DELAY = 8

N_EPISODES = 100
EVAL_SEED = 10000

results = []


# ==========================================
# 3. Load network architecture
# ==========================================

env = DelayAwareWrapper(
    gym.make("CartPole-v1"),
    delays=(3,),
    max_delay=MAX_DELAY
)

network_env = SimpleNamespace(
    single_observation_space=env.observation_space,
    single_action_space=env.action_space
)

env.close()


# ==========================================
# 4. Evaluate all three models
# ==========================================

for group, model_path in MODEL_PATHS.items():

    print(f"\n========== {group.upper()} ==========")

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = QNetwork(network_env)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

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
                "group": group,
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
            f"Delay {delay * 20:3d} ms: "
            f"Mean = {np.mean(returns):7.2f}, "
            f"Success = "
            f"{np.mean(np.array(returns) >= 500):.2%}"
        )


# ==========================================
# 5. Save raw data
# ==========================================

df = pd.DataFrame(results)

df.to_csv(
    RAW_DIR / "pilot_group_comparison_episodes.csv",
    index=False
)

assert len(df) == 3 * 9 * 100


# ==========================================
# 6. Statistical summary
# ==========================================

summary = df.groupby(
    ["group", "delay_steps", "delay_ms"]
).agg(
    mean_return=("return", "mean"),
    episode_sd=("return", "std"),
    success_rate=("success", "mean")
).reset_index()

summary.to_csv(
    RESULTS_DIR / "pilot_group_comparison.csv",
    index=False
)

print("\n========== MEAN RETURN COMPARISON ==========")

print(
    summary.pivot(
        index="delay_ms",
        columns="group",
        values="mean_return"
    ).round(2).to_string()
)

print("\n========== SUCCESS RATE COMPARISON (%) ==========")

print(
    (
        summary.pivot(
            index="delay_ms",
            columns="group",
            values="success_rate"
        ) * 100
    ).round(2).to_string()
)


# ==========================================
# 7. Generalisation to unseen high delays
# ==========================================

unseen = df[
    df["delay_steps"].isin([6, 7, 8])
]

generalisation = unseen.groupby("group").agg(
    unseen_mean_return=("return", "mean"),
    unseen_success_rate=("success", "mean")
).reset_index()

generalisation.to_csv(
    RESULTS_DIR / "pilot_generalisation_summary.csv",
    index=False
)

print("\n========== UNSEEN DELAY GENERALISATION ==========")
print("Evaluation delays: 120, 140 and 160 ms")
print(generalisation.round(4).to_string(index=False))


# ==========================================
# 8. Mean return comparison figure
# ==========================================

fig, ax = plt.subplots(figsize=(7, 4.5))

markers = {
    "Fixed": "o",
    "Narrow": "s",
    "Wide": "^"
}

for group in MODEL_PATHS:

    data = summary[
        summary["group"] == group
    ].sort_values("delay_ms")

    ax.plot(
        data["delay_ms"],
        data["mean_return"],
        marker=markers[group],
        linewidth=1.8,
        label=group
    )

ax.axvspan(
    110, 165,
    color="gray",
    alpha=0.12,
    label="Unseen high delays"
)

ax.set_xlabel("Action execution delay (ms)")
ax.set_ylabel("Mean episodic return")
ax.set_xticks(range(0, 161, 20))
ax.set_ylim(0, 550)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "pilot_groups_return.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / "pilot_groups_return.pdf",
    bbox_inches="tight"
)


# ==========================================
# 9. Success rate comparison figure
# ==========================================

fig, ax = plt.subplots(figsize=(7, 4.5))

for group in MODEL_PATHS:

    data = summary[
        summary["group"] == group
    ].sort_values("delay_ms")

    ax.plot(
        data["delay_ms"],
        data["success_rate"] * 100,
        marker=markers[group],
        linewidth=1.8,
        label=group
    )

ax.axvspan(
    110, 165,
    color="gray",
    alpha=0.12,
    label="Unseen high delays"
)

ax.set_xlabel("Action execution delay (ms)")
ax.set_ylabel("Success rate (%)")
ax.set_xticks(range(0, 161, 20))
ax.set_ylim(0, 105)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "pilot_groups_success.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / "pilot_groups_success.pdf",
    bbox_inches="tight"
)

print("\nPilot comparison completed successfully.")

plt.show()
