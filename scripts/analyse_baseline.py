
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# ==================================================
# 1. Project paths and analysis settings
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

RUNS_DIR = ROOT / "cleanrl" / "runs"
RESULTS_DIR = ROOT / "results" / "processed"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [1, 2, 3]
TOTAL_STEPS = 500_000
BIN_SIZE = 10_000
FINAL_WINDOW = 100

all_data = []
summary = []


# ==================================================
# 2. Extract original TensorBoard data
# ==================================================

for seed in SEEDS:

    run_dirs = sorted(
        RUNS_DIR.glob(f"CartPole-v1__baseline__{seed}__*")
    )

    if len(run_dirs) != 1:
        raise RuntimeError(
            f"Expected one run for seed {seed}, "
            f"found {len(run_dirs)}."
        )

    run_dir = run_dirs[0]

    print(f"\nReading Seed {seed}:")
    print(run_dir.name)

    accumulator = EventAccumulator(
        str(run_dir),
        size_guidance={"scalars": 0}
    )

    accumulator.Reload()

    events = accumulator.Scalars(
        "charts/episodic_return"
    )

    df = pd.DataFrame({
        "seed": seed,
        "step": [event.step for event in events],
        "return": [event.value for event in events],
        "wall_time": [event.wall_time for event in events]
    })

    df = df.sort_values("step").reset_index(drop=True)

    if len(df) < FINAL_WINDOW:
        raise RuntimeError(
            f"Seed {seed} has insufficient episodes."
        )

    all_data.append(df)

    # Last 100 completed training episodes
    final_returns = df["return"].tail(FINAL_WINDOW)

    summary.append({
        "seed": seed,
        "episodes": len(df),
        "final_step": df["step"].iloc[-1],
        "last_return": df["return"].iloc[-1],
        "final_mean": final_returns.mean(),
        "final_std": final_returns.std(ddof=1),
        "success_rate": (final_returns >= 500).mean(),
        "logged_duration_s": (
            df["wall_time"].iloc[-1]
            - df["wall_time"].iloc[0]
        )
    })


# ==================================================
# 3. Save extracted data and calculate statistics
# ==================================================

raw_df = pd.concat(all_data, ignore_index=True)
summary_df = pd.DataFrame(summary)

raw_df.to_csv(
    RESULTS_DIR / "baseline_episodes.csv",
    index=False
)

summary_df.to_csv(
    RESULTS_DIR / "baseline_summary.csv",
    index=False
)

overall_mean = summary_df["final_mean"].mean()
overall_std = summary_df["final_mean"].std(ddof=1)

print("\n========== BASELINE RESULTS ==========")
print(summary_df.round(4).to_string(index=False))

print("\nFinal performance across seeds:")
print(f"Mean return: {overall_mean:.2f}")
print(f"Standard deviation: {overall_std:.2f}")
print(f"Mean ± SD: {overall_mean:.2f} ± {overall_std:.2f}")

print(
    f"Mean success rate: "
    f"{summary_df['success_rate'].mean() * 100:.2f}%"
)


# ==================================================
# 4. Align learning curves by environment steps
# ==================================================

raw_df["step_bin"] = (
    (raw_df["step"] // BIN_SIZE) + 1
) * BIN_SIZE

# Calculate each seed's mean within each step interval
binned = raw_df.groupby(
    ["seed", "step_bin"]
)["return"].mean().unstack("seed")

binned = binned.reindex(columns=SEEDS)

# Use only intervals containing all three seeds
binned = binned.dropna()

mean_curve = binned.mean(axis=1)
std_curve = binned.std(axis=1, ddof=1)

curve_df = pd.DataFrame({
    "step": mean_curve.index,
    "mean_return": mean_curve.values,
    "std_return": std_curve.values
})

curve_df.to_csv(
    RESULTS_DIR / "baseline_learning_curve.csv",
    index=False
)


# ==================================================
# 5. Generate publication figures
# ==================================================

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "figure.dpi": 150
})

# Figure 1: Individual learning curves

fig, ax = plt.subplots(figsize=(6, 4))

for seed in SEEDS:
    ax.plot(
        binned.index,
        binned[seed],
        label=f"Seed {seed}",
        linewidth=1.2
    )

ax.set_xlabel("Environment steps")
ax.set_ylabel("Mean episodic return")
ax.set_xlim(0, TOTAL_STEPS)
ax.set_ylim(0, 520)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "baseline_individual_seeds.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / "baseline_individual_seeds.png",
    dpi=300,
    bbox_inches="tight"
)

# Figure 2: Mean learning curve with uncertainty

fig, ax = plt.subplots(figsize=(6, 4))

ax.plot(
    mean_curve.index,
    mean_curve.values,
    linewidth=1.8,
    label="DQN (3 seeds)"
)

ax.fill_between(
    mean_curve.index,
    mean_curve.values - std_curve.values,
    mean_curve.values + std_curve.values,
    alpha=0.2,
    label="±1 standard deviation"
)

ax.axhline(
    500,
    linestyle="--",
    linewidth=1,
    color="gray",
    label="Maximum return"
)

ax.set_xlabel("Environment steps")
ax.set_ylabel("Mean episodic return")
ax.set_xlim(0, TOTAL_STEPS)
ax.set_ylim(0, 550)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "baseline_mean_sd.pdf",
    bbox_inches="tight"
)

fig.savefig(
    FIGURES_DIR / "baseline_mean_sd.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nAnalysis completed.")
print(f"Results saved to: {RESULTS_DIR}")
print(f"Figures saved to: {FIGURES_DIR}")

plt.show()
