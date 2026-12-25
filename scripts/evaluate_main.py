
from pathlib import Path
from types import SimpleNamespace
import sys
import json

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

torch.set_num_threads(1)

# ==========================================
# 2. Experimental settings
# ==========================================

GROUPS = ["fixed", "narrow", "wide"]
SEEDS = list(range(11, 21))

DELAYS = list(range(9))
UNSEEN_DELAYS = [6, 7, 8]

MAX_DELAY = 8
N_EPISODES = 100
EVAL_SEED = 20000

DISTRIBUTIONS = {
    "fixed": {
        "delays": [3],
        "probabilities": [1.0]
    },
    "narrow": {
        "delays": [2, 3, 4],
        "probabilities": [0.25, 0.5, 0.25]
    },
    "wide": {
        "delays": [1, 3, 5],
        "probabilities": [0.25, 0.5, 0.25]
    }
}

results = []
training_records = []
model_paths = {}

# ==========================================
# 3. Find and validate the trained models
# ==========================================

for group in GROUPS:

    for seed in SEEDS:

        paths = sorted(
            RUNS_DIR.glob(
                f"CartPole-v1__main_{group}__{seed}__*/"
                f"main_{group}.cleanrl_model"
            )
        )

        if len(paths) != 1:
            raise RuntimeError(
                f"Expected one model for {group}, "
                f"seed {seed}, found {len(paths)}."
            )

        model_path = paths[0]

        with open(model_path.parent / "config.json") as f:
            config = json.load(f)

        expected = {
            "delay_group": group,
            "seed": seed,
            "total_timesteps": 500000,
            "env_id": "CartPole-v1",
            "max_delay": MAX_DELAY,
            "learning_rate": 2.5e-4,
            "gamma": 0.99,
            "buffer_size": 10000,
            "batch_size": 128,
            "learning_starts": 10000,
            "train_frequency": 10,
            "target_network_frequency": 500,
            "tau": 1.0,
            "start_e": 1.0,
            "end_e": 0.05,
            "exploration_fraction": 0.5,
            "num_envs": 1,
            "cuda": False,
            "delay_distribution": DISTRIBUTIONS[group]
        }

        for key, value in expected.items():
            if config.get(key) != value:
                raise RuntimeError(
                    f"Configuration mismatch: "
                    f"{group}, seed {seed}, {key}. "
                    f"Expected {value}, "
                    f"got {config.get(key)}"
                )

        with open(
            model_path.parent / "training_summary.json"
        ) as f:
            train_summary = json.load(f)

        if sum(train_summary["delay_step_counts"]) != 500000:
            raise RuntimeError(
                f"Incomplete training: {group}, seed {seed}"
            )

        training_records.append({
            "group": group,
            "training_seed": seed,
            "model_path": str(model_path.relative_to(ROOT)),
            "actual_mean_delay_steps":
                train_summary["actual_mean_delay_steps"],
            "actual_delay_variance":
                train_summary["actual_delay_variance"],
            "training_duration_s":
                train_summary["training_duration_s"]
        })

        model_paths[(group, seed)] = model_path

print(f"Validated {len(model_paths)} trained models.")

pd.DataFrame(training_records).to_csv(
    RESULTS_DIR / "main_training_summary.csv",
    index=False
)

# ==========================================
# 4. Define network architecture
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
# 5. Evaluate all 30 trained models
# ==========================================

for index, ((group, seed), model_path) in enumerate(
    model_paths.items(), start=1
):

    print(f"\n========== MODEL {index}/30 ==========")
    print(f"Group: {group} | Seed: {seed}")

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

        with torch.inference_mode():

            for episode in range(N_EPISODES):

                evaluation_seed = EVAL_SEED + episode

                obs, _ = env.reset(
                    seed=evaluation_seed
                )

                done = False
                total_reward = 0.0

                while not done:

                    state = torch.as_tensor(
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
                    "training_seed": seed,
                    "evaluation_seed": evaluation_seed,
                    "episode": episode,
                    "delay_steps": delay,
                    "delay_ms": delay * 20,
                    "return": total_reward,
                    "success": int(total_reward >= 500)
                })

        env.close()

        print(
            f"Delay {delay * 20:3d} ms | "
            f"Mean = {np.mean(returns):7.2f} | "
            f"Success = "
            f"{np.mean(np.array(returns) >= 500):.2%}"
        )

    # Save raw results after each completed model

    pd.DataFrame(results).to_csv(
        RAW_DIR / "main_evaluation_episodes.csv",
        index=False
    )

# ==========================================
# 6. Validate evaluation data
# ==========================================

df = pd.DataFrame(results)

assert len(df) == 27000

assert not df.duplicated([
    "group",
    "training_seed",
    "delay_steps",
    "evaluation_seed"
]).any()

assert df["return"].between(0, 500).all()

print(f"\nTotal evaluation episodes: {len(df)}")

# ==========================================
# 7. Calculate results for each training seed
# ==========================================

seed_summary = df.groupby([
    "group",
    "training_seed",
    "delay_steps",
    "delay_ms"
]).agg(
    mean_return=("return", "mean"),
    episode_sd=("return", "std"),
    success_rate=("success", "mean")
).reset_index()

seed_summary.to_csv(
    RESULTS_DIR / "main_seed_summary.csv",
    index=False
)

# ==========================================
# 8. Calculate statistics across seeds
# ==========================================

summary = seed_summary.groupby([
    "group",
    "delay_steps",
    "delay_ms"
]).agg(
    mean_return=("mean_return", "mean"),
    std_return=("mean_return", "std"),
    mean_success_rate=("success_rate", "mean"),
    std_success_rate=("success_rate", "std"),
    n_seeds=("training_seed", "nunique")
).reset_index()

assert (summary["n_seeds"] == 10).all()

summary.to_csv(
    RESULTS_DIR / "main_delay_summary.csv",
    index=False
)

print("\n========== MAIN MEAN RETURN ==========")

print(
    summary.pivot(
        index="delay_ms",
        columns="group",
        values="mean_return"
    ).round(2).to_string()
)

print("\n========== MAIN SUCCESS RATE (%) ==========")

print(
    (
        summary.pivot(
            index="delay_ms",
            columns="group",
            values="mean_success_rate"
        ) * 100
    ).round(2).to_string()
)

# ==========================================
# 9. Generalisation to unseen high delays
# ==========================================

unseen = seed_summary[
    seed_summary["delay_steps"].isin(UNSEEN_DELAYS)
]

generalisation_seed = unseen.groupby([
    "group",
    "training_seed"
]).agg(
    unseen_mean_return=("mean_return", "mean"),
    unseen_success_rate=("success_rate", "mean")
).reset_index()

generalisation_seed.to_csv(
    RESULTS_DIR / "main_generalisation_by_seed.csv",
    index=False
)

generalisation = generalisation_seed.groupby(
    "group"
).agg(
    mean_return=("unseen_mean_return", "mean"),
    std_return=("unseen_mean_return", "std"),
    mean_success_rate=("unseen_success_rate", "mean"),
    std_success_rate=("unseen_success_rate", "std"),
    n_seeds=("training_seed", "nunique")
).reset_index()

generalisation.to_csv(
    RESULTS_DIR / "main_generalisation_summary.csv",
    index=False
)

print("\n========== UNSEEN DELAY GENERALISATION ==========")
print("Evaluation delays: 120, 140 and 160 ms")
print(generalisation.round(4).to_string(index=False))

# ==========================================
# 10. Nominal performance
# ==========================================

nominal = summary[
    summary["delay_steps"].isin([0, 3])
]

print("\n========== NOMINAL PERFORMANCE ==========")

print(
    nominal[
        [
            "group",
            "delay_ms",
            "mean_return",
            "std_return",
            "mean_success_rate"
        ]
    ].round(4).to_string(index=False)
)

# ==========================================
# 11. Plot mean return and success rate
# ==========================================

colors = {
    "fixed": "tab:blue",
    "narrow": "tab:orange",
    "wide": "tab:green"
}

markers = {
    "fixed": "o",
    "narrow": "s",
    "wide": "^"
}

metrics = [
    (
        "mean_return",
        "std_return",
        1,
        "Mean episodic return",
        "main_return"
    ),
    (
        "mean_success_rate",
        "std_success_rate",
        100,
        "Success rate (%)",
        "main_success"
    )
]

for mean_col, std_col, scale, ylabel, filename in metrics:

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for group in GROUPS:

        data = summary[
            summary["group"] == group
        ].sort_values("delay_ms")

        ax.errorbar(
            data["delay_ms"],
            data[mean_col] * scale,
            yerr=data[std_col] * scale,
            marker=markers[group],
            color=colors[group],
            linewidth=1.8,
            capsize=3,
            label=group.capitalize()
        )

    ax.axvspan(
        110, 165,
        color="gray",
        alpha=0.12,
        label="Unseen high delays"
    )

    ax.set_xlabel("Action execution delay (ms)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(0, 161, 20))
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

# ==========================================
# 12. Generalisation boxplot
# ==========================================

fig, ax = plt.subplots(figsize=(6, 4.5))

box_data = [
    generalisation_seed[
        generalisation_seed["group"] == group
    ]["unseen_mean_return"].to_numpy()
    for group in GROUPS
]

ax.boxplot(
    box_data,
    tick_labels=[g.capitalize() for g in GROUPS],
    showmeans=True
)

rng = np.random.default_rng(42)

for i, group in enumerate(GROUPS, start=1):

    values = box_data[i - 1]

    jitter = rng.uniform(
        -0.08, 0.08, len(values)
    )

    ax.scatter(
        i + jitter,
        values,
        color=colors[group],
        alpha=0.8,
        zorder=3
    )

ax.set_ylabel("Unseen-delay mean return")
ax.set_xlabel("Training delay distribution")
ax.set_ylim(0, 520)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "main_generalisation_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / "main_generalisation_boxplot.pdf",
    bbox_inches="tight"
)

print("\nMain evaluation completed successfully.")

plt.show()
