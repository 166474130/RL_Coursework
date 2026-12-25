import unittest

import gymnasium as gym
import numpy as np

from src.delay_aware import DelayAwareWrapper


class TestDelayAware(unittest.TestCase):

    def test_observation_shape(self):

        env = DelayAwareWrapper(
            gym.make("CartPole-v1"),
            delays=(3,)
        )

        obs, info = env.reset(seed=42)

        self.assertEqual(obs.shape, (13,))
        self.assertTrue(
            env.observation_space.contains(obs)
        )

        env.close()

    def test_action_history(self):

        env = DelayAwareWrapper(
            gym.make("CartPole-v1"),
            delays=(3,)
        )

        obs, info = env.reset(seed=42)

        expected = np.zeros(8)

        expected[:3] = (
            2 * np.array(info["pending_actions"]) - 1
        )

        np.testing.assert_allclose(
            obs[4:12], expected
        )

        self.assertAlmostEqual(
            float(obs[-1]), 3 / 8
        )

        obs, _, _, _, info = env.step(1)

        expected[:3] = (
            2 * np.array(info["pending_actions"]) - 1
        )

        np.testing.assert_allclose(
            obs[4:12], expected
        )

        env.close()

    def test_randomised_delays(self):

        env = DelayAwareWrapper(
            gym.make("CartPole-v1"),
            delays=(1, 3, 5),
            probabilities=(0.25, 0.5, 0.25)
        )

        sampled = []

        for i in range(100):

            obs, info = env.reset(
                seed=42 if i == 0 else None
            )

            delay = info["delay_steps"]

            sampled.append(delay)

            self.assertIn(delay, [1, 3, 5])
            self.assertEqual(obs.shape, (13,))

            self.assertEqual(
                len(info["pending_actions"]),
                delay
            )

        self.assertEqual(
            set(sampled), {1, 3, 5}
        )

        env.close()

    def test_reproducibility(self):

        env = DelayAwareWrapper(
            gym.make("CartPole-v1"),
            delays=(1, 3, 5),
            probabilities=(0.25, 0.5, 0.25)
        )

        obs1, info1 = env.reset(seed=42)
        obs2, info2 = env.reset(seed=42)

        self.assertEqual(
            info1["delay_steps"],
            info2["delay_steps"]
        )

        np.testing.assert_allclose(obs1, obs2)

        env.close()


if __name__ == "__main__":
    unittest.main()
