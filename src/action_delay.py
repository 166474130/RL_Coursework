from collections import deque

import gymnasium as gym
import numpy as np


class ActionDelayWrapper(gym.Wrapper):
    """Introduce a fixed action execution delay."""

    def __init__(self, env, delay_steps=0):
        super().__init__(env)

        if not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError(
                "delay_steps must be a non-negative integer."
            )

        self.delay_steps = delay_steps
        self.action_buffer = deque()
        self.buffer_rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):

        obs, info = self.env.reset(
            seed=seed,
            options=options
        )

        # Independent random generator for initial actions
        if seed is not None:
            self.buffer_rng = np.random.default_rng(
                np.random.SeedSequence([seed, 12345])
            )

        self.action_buffer.clear()

        # Initialise pending actions
        for _ in range(self.delay_steps):
            action = int(
                self.buffer_rng.integers(
                    self.action_space.n
                )
            )

            self.action_buffer.append(action)

        info["delay_steps"] = self.delay_steps
        info["pending_actions"] = list(
            self.action_buffer
        )

        return obs, info

    def step(self, action):

        # Add the newly selected action
        self.action_buffer.append(int(action))

        # Execute the oldest pending action
        executed_action = self.action_buffer.popleft()

        obs, reward, terminated, truncated, info = (
            self.env.step(executed_action)
        )

        info["selected_action"] = int(action)
        info["executed_action"] = executed_action
        info["delay_steps"] = self.delay_steps
        info["pending_actions"] = list(
            self.action_buffer
        )

        return (
            obs,
            reward,
            terminated,
            truncated,
            info
        )
