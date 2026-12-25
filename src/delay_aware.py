import gymnasium as gym
import numpy as np

from src.action_delay import ActionDelayWrapper


class DelayAwareWrapper(ActionDelayWrapper):
    """Episode-level delay randomisation with augmented observations."""

    def __init__(
        self,
        env,
        delays=(3,),
        probabilities=None,
        max_delay=8
    ):
        super().__init__(env, delay_steps=0)

        self.delays = np.asarray(delays, dtype=int)
        self.max_delay = max_delay

        if len(self.delays) == 0:
            raise ValueError("At least one delay is required.")

        if np.any(self.delays < 0):
            raise ValueError("Delays must be non-negative.")

        if np.any(self.delays > self.max_delay):
            raise ValueError("Delay exceeds max_delay.")

        if probabilities is None:
            probabilities = (
                np.ones(len(self.delays))
                / len(self.delays)
            )

        self.probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        if len(self.probabilities) != len(self.delays):
            raise ValueError("Invalid probability length.")

        if np.any(self.probabilities < 0):
            raise ValueError("Negative probability.")

        if not np.isclose(self.probabilities.sum(), 1):
            raise ValueError("Probabilities must sum to 1.")

        self.delay_rng = np.random.default_rng()

        # Observation space:
        # physical state + pending actions + delay
        low = np.concatenate([
            env.observation_space.low,
            -np.ones(max_delay),
            [0.0]
        ]).astype(np.float32)

        high = np.concatenate([
            env.observation_space.high,
            np.ones(max_delay),
            [1.0]
        ]).astype(np.float32)

        self.observation_space = gym.spaces.Box(
            low=low,
            high=high,
            dtype=np.float32
        )

    def augment_observation(self, obs):

        history = np.zeros(
            self.max_delay,
            dtype=np.float32
        )

        # Encode actions:
        # left = -1, right = +1, padding = 0
        for i, action in enumerate(self.action_buffer):
            history[i] = 2 * action - 1

        delay_feature = np.array([
            self.delay_steps / self.max_delay
        ], dtype=np.float32)

        return np.concatenate([
            obs,
            history,
            delay_feature
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):

        if seed is not None:
            self.delay_rng = np.random.default_rng(
                np.random.SeedSequence([seed, 54321])
            )

        # Sample one delay per episode
        self.delay_steps = int(
            self.delay_rng.choice(
                self.delays,
                p=self.probabilities
            )
        )

        obs, info = super().reset(
            seed=seed,
            options=options
        )

        return self.augment_observation(obs), info

    def step(self, action):

        obs, reward, terminated, truncated, info = (
            super().step(action)
        )

        return (
            self.augment_observation(obs),
            reward,
            terminated,
            truncated,
            info
        )
