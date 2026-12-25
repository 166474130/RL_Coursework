# Adapted from CleanRL (Huang et al., 2022).
# Original repository: https://github.com/vwxyzjn/cleanrl
# Licensed under the MIT License.

import sys
from pathlib import Path

# Project paths: must be configured before local imports
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cleanrl"))

import os
import random
import time
import json
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro

from torch.utils.tensorboard import SummaryWriter

from src.delay_aware import DelayAwareWrapper
from cleanrl_utils.buffers import ReplayBuffer
# ==================================================
# 2. Experimental groups
# ==================================================

DELAY_GROUPS = {
    "fixed": {
        "delays": (3,),
        "probabilities": (1.0,)
    },

    "narrow": {
        "delays": (2, 3, 4),
        "probabilities": (0.25, 0.5, 0.25)
    },

    "wide": {
        "delays": (1, 3, 5),
        "probabilities": (0.25, 0.5, 0.25)
    }
}


# ==================================================
# 3. Experiment arguments
# ==================================================

@dataclass
class Args:

    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""

    seed: int = 1
    """seed of the experiment"""

    torch_deterministic: bool = True
    """whether deterministic cuDNN operations are enabled"""

    cuda: bool = True
    """whether CUDA is enabled"""

    track: bool = False
    """whether to track experiments with Weights and Biases"""

    wandb_project_name: str = "cleanRL"
    wandb_entity: str = None

    capture_video: bool = False
    save_model: bool = True

    upload_model: bool = False
    hf_entity: str = ""

    # Delay-specific arguments

    delay_group: str = "fixed"
    """fixed, narrow or wide delay distribution"""

    max_delay: int = 8
    """maximum supported action delay"""

    # Original DQN hyperparameters

    env_id: str = "CartPole-v1"

    total_timesteps: int = 500000

    learning_rate: float = 2.5e-4

    num_envs: int = 1

    buffer_size: int = 10000

    gamma: float = 0.99

    tau: float = 1.0

    target_network_frequency: int = 500

    batch_size: int = 128

    start_e: float = 1.0

    end_e: float = 0.05

    exploration_fraction: float = 0.5

    learning_starts: int = 10000

    train_frequency: int = 10


# ==================================================
# 4. Delay-aware environment
# ==================================================

def make_env(
    env_id,
    seed,
    idx,
    capture_video,
    run_name,
    delay_group="fixed",
    max_delay=8
):

    def thunk():

        if capture_video and idx == 0:

            env = gym.make(
                env_id,
                render_mode="rgb_array"
            )

            env = gym.wrappers.RecordVideo(
                env,
                f"videos/{run_name}"
            )

        else:

            env = gym.make(env_id)

        # Select the delay distribution

        config = DELAY_GROUPS[delay_group]

        # Apply our delay-aware wrapper

        env = DelayAwareWrapper(
            env,
            delays=config["delays"],
            probabilities=config["probabilities"],
            max_delay=max_delay
        )

        env = gym.wrappers.RecordEpisodeStatistics(env)

        env.action_space.seed(seed)

        return env

    return thunk


# ==================================================
# 5. Original CleanRL DQN network
# ==================================================

class QNetwork(nn.Module):

    def __init__(self, env):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                np.array(
                    env.single_observation_space.shape
                ).prod(),
                120
            ),

            nn.ReLU(),

            nn.Linear(120, 84),

            nn.ReLU(),

            nn.Linear(
                84,
                env.single_action_space.n
            )
        )

    def forward(self, x):

        return self.network(x)


# ==================================================
# 6. Original epsilon schedule
# ==================================================

def linear_schedule(
    start_e: float,
    end_e: float,
    duration: int,
    t: int
):

    slope = (end_e - start_e) / duration

    return max(
        slope * t + start_e,
        end_e
    )


# ==================================================
# 7. Main training program
# ==================================================

if __name__ == "__main__":

    args = tyro.cli(Args)

    assert args.num_envs == 1, (
        "Only one environment is supported."
    )

    if args.delay_group not in DELAY_GROUPS:

        raise ValueError(
            f"Unknown delay group: {args.delay_group}"
        )

    if args.max_delay <= 0:

        raise ValueError(
            "max_delay must be positive."
        )

    if args.env_id != "CartPole-v1":

        raise ValueError(
            "This experiment is designed for CartPole-v1."
        )

    if args.upload_model:

        raise ValueError(
            "Model uploading is disabled in this training script."
        )

    delay_config = DELAY_GROUPS[args.delay_group]

    if max(delay_config["delays"]) > args.max_delay:

        raise ValueError(
            "Training delay exceeds max_delay."
        )

    run_name = (
        f"{args.env_id}__"
        f"{args.exp_name}__"
        f"{args.seed}__"
        f"{int(time.time())}"
    )

    run_dir = Path("runs") / run_name

    run_dir.mkdir(parents=True, exist_ok=True)

    # Display experimental configuration

    print("\n========== EXPERIMENT CONFIGURATION ==========")

    print(f"Environment: {args.env_id}")
    print(f"Delay group: {args.delay_group}")
    print(f"Training delays: {delay_config['delays']}")
    print(f"Probabilities: {delay_config['probabilities']}")
    print(f"Seed: {args.seed}")
    print(f"Total timesteps: {args.total_timesteps}")
    print(f"Maximum delay: {args.max_delay}")

    # Save configuration for reproducibility

    experiment_config = vars(args).copy()

    experiment_config["delay_distribution"] = delay_config

    with open(run_dir / "config.json", "w") as file:

        json.dump(
            experiment_config,
            file,
            indent=4
        )

    # Optional experiment tracking

    if args.track:

        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True
        )

    writer = SummaryWriter(str(run_dir))

    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % (
            "\n".join(
                [
                    f"|{key}|{value}|"
                    for key, value in vars(args).items()
                ]
            )
        )
    )

    # ==================================================
    # 8. Random seeds
    # ==================================================

    random.seed(args.seed)

    np.random.seed(args.seed)

    torch.manual_seed(args.seed)

    torch.backends.cudnn.deterministic = (
        args.torch_deterministic
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and args.cuda
        else "cpu"
    )

    print(f"Device: {device}")

    # ==================================================
    # 9. Environment setup
    # ==================================================

    envs = gym.vector.SyncVectorEnv(
        [
            make_env(
                args.env_id,
                args.seed + i,
                i,
                args.capture_video,
                run_name,
                delay_group=args.delay_group,
                max_delay=args.max_delay
            )
            for i in range(args.num_envs)
        ]
    )

    assert isinstance(
        envs.single_action_space,
        gym.spaces.Discrete
    ), "Only discrete action spaces are supported."

    print(
        "Observation space:",
        envs.single_observation_space.shape
    )

    print(
        "Action space:",
        envs.single_action_space.n
    )

    # ==================================================
    # 10. Q-network and target network
    # ==================================================

    q_network = QNetwork(envs).to(device)

    optimizer = optim.Adam(
        q_network.parameters(),
        lr=args.learning_rate
    )

    target_network = QNetwork(envs).to(device)

    target_network.load_state_dict(
        q_network.state_dict()
    )

    # ==================================================
    # 11. Experience replay
    # ==================================================

    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        handle_timeout_termination=False
    )

    start_time = time.time()

    # ==================================================
    # 12. Initialise environment and delay statistics
    # ==================================================

    obs, _ = envs.reset(seed=args.seed)

    delay_step_counts = np.zeros(
        args.max_delay + 1,
        dtype=np.int64
    )

    delay_episode_counts = np.zeros(
        args.max_delay + 1,
        dtype=np.int64
    )

    # ==================================================
    # 13. Main DQN training loop
    # ==================================================

    for global_step in range(args.total_timesteps):

        # Record the current action delay

        current_delay = int(
            round(
                float(obs[0, -1]) * args.max_delay
            )
        )

        delay_step_counts[current_delay] += 1

        # ----------------------------------------------
        # Epsilon-greedy exploration
        # ----------------------------------------------

        epsilon = linear_schedule(
            args.start_e,
            args.end_e,
            args.exploration_fraction
            * args.total_timesteps,
            global_step
        )

        if random.random() < epsilon:

            actions = np.array(
                [
                    envs.single_action_space.sample()
                    for _ in range(envs.num_envs)
                ]
            )

        else:

            q_values = q_network(
                torch.Tensor(obs).to(device)
            )

            actions = torch.argmax(
                q_values,
                dim=1
            ).cpu().numpy()

        # ----------------------------------------------
        # Execute the selected action
        # ----------------------------------------------

        (
            next_obs,
            rewards,
            terminations,
            truncations,
            infos
        ) = envs.step(actions)

        # ----------------------------------------------
        # Record completed episodes
        # ----------------------------------------------

        if "final_info" in infos:

            for info in infos["final_info"]:

                if info and "episode" in info:

                    delay_episode_counts[
                        current_delay
                    ] += 1

                    print(
                        f"global_step={global_step}, "
                        f"episodic_return="
                        f"{info['episode']['r']}, "
                        f"delay={current_delay}"
                    )

                    writer.add_scalar(
                        "charts/episodic_return",
                        info["episode"]["r"],
                        global_step
                    )

                    writer.add_scalar(
                        "charts/episodic_length",
                        info["episode"]["l"],
                        global_step
                    )

                    writer.add_scalar(
                        "charts/episode_delay_steps",
                        current_delay,
                        global_step
                    )

        if global_step % 100 == 0:

            writer.add_scalar(
                "charts/epsilon",
                epsilon,
                global_step
            )

        # ----------------------------------------------
        # Save experience in replay buffer
        # ----------------------------------------------

        real_next_obs = next_obs.copy()

        for idx, trunc in enumerate(truncations):

            if trunc:

                real_next_obs[idx] = (
                    infos["final_observation"][idx]
                )

        rb.add(
            obs,
            real_next_obs,
            actions,
            rewards,
            terminations,
            infos
        )

        obs = next_obs

        # ----------------------------------------------
        # DQN learning
        # ----------------------------------------------

        if global_step > args.learning_starts:

            if global_step % args.train_frequency == 0:

                data = rb.sample(args.batch_size)

                # Bellman target

                with torch.no_grad():

                    target_max, _ = target_network(
                        data.next_observations
                    ).max(dim=1)

                    td_target = (
                        data.rewards.flatten()
                        + args.gamma
                        * target_max
                        * (1 - data.dones.flatten())
                    )

                # Current Q-value

                old_val = q_network(
                    data.observations
                ).gather(
                    1,
                    data.actions
                ).squeeze()

                # Original DQN loss

                loss = F.mse_loss(
                    td_target,
                    old_val
                )

                # Record training metrics

                if global_step % 100 == 0:

                    writer.add_scalar(
                        "losses/td_loss",
                        loss.item(),
                        global_step
                    )

                    writer.add_scalar(
                        "losses/q_values",
                        old_val.mean().item(),
                        global_step
                    )

                    sps = int(
                        global_step
                        / (time.time() - start_time)
                    )

                    print("SPS:", sps)

                    writer.add_scalar(
                        "charts/SPS",
                        sps,
                        global_step
                    )

                # Optimise the Q-network

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

            # ------------------------------------------
            # Update target network
            # ------------------------------------------

            if (
                global_step
                % args.target_network_frequency
                == 0
            ):

                for (
                    target_network_param,
                    q_network_param
                ) in zip(
                    target_network.parameters(),
                    q_network.parameters()
                ):

                    target_network_param.data.copy_(
                        args.tau * q_network_param.data
                        + (1.0 - args.tau)
                        * target_network_param.data
                    )

    # ==================================================
    # 14. Save actual training delay distribution
    # ==================================================

    training_duration = time.time() - start_time

    print(
        "\n========== ACTUAL TRAINING DELAY DISTRIBUTION =========="
    )

    for delay, count in enumerate(delay_step_counts):

        proportion = (
            count / args.total_timesteps
        )

        print(
            f"Delay {delay}: "
            f"{count} steps, "
            f"{proportion:.2%}, "
            f"{delay_episode_counts[delay]} "
            f"completed episodes"
        )

    np.save(
        run_dir / "delay_step_counts.npy",
        delay_step_counts
    )

    np.save(
        run_dir / "delay_episode_counts.npy",
        delay_episode_counts
    )

    # Confirm all training steps were recorded

    assert delay_step_counts.sum() == args.total_timesteps

    # Calculate actual step-weighted delay statistics

    delay_values = np.arange(
        args.max_delay + 1
    )

    delay_weights = (
        delay_step_counts
        / delay_step_counts.sum()
    )

    actual_mean_delay = float(
        np.sum(
            delay_values * delay_weights
        )
    )

    actual_delay_variance = float(
        np.sum(
            delay_weights
            * (delay_values - actual_mean_delay) ** 2
        )
    )

    training_summary = {
        "delay_group": args.delay_group,
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "completed_episodes": int(
            delay_episode_counts.sum()
        ),
        "actual_mean_delay_steps": actual_mean_delay,
        "actual_delay_variance": actual_delay_variance,
        "training_duration_s": training_duration,
        "delay_step_counts": delay_step_counts.tolist(),
        "delay_episode_counts": delay_episode_counts.tolist()
    }

    with open(
        run_dir / "training_summary.json",
        "w"
    ) as file:

        json.dump(
            training_summary,
            file,
            indent=4
        )

    print(
        f"\nActual mean delay: "
        f"{actual_mean_delay:.4f} steps"
    )

    print(
        f"Actual delay variance: "
        f"{actual_delay_variance:.4f}"
    )

    print(
        f"Training time: "
        f"{training_duration:.2f} seconds"
    )

    # ==================================================
    # 15. Save trained model
    # ==================================================

    if args.save_model:

        model_path = (
            run_dir
            / f"{args.exp_name}.cleanrl_model"
        )

        torch.save(
            q_network.state_dict(),
            model_path
        )

        print(f"Model saved to {model_path}")
    envs.close()
    writer.close()

    print("\nTraining completed successfully.")

    # ==================================================
    # 16. Close environment and TensorBoard writer
    # ==================================================

    envs.close()

    writer.close()

    print("\nTraining completed successfully.")
