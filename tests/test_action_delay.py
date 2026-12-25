import unittest

import gymnasium as gym
import numpy as np

from src.action_delay import ActionDelayWrapper


class TestActionDelay(unittest.TestCase):

    def test_zero_delay(self):

        original = gym.make("CartPole-v1")

        delayed = ActionDelayWrapper(
            gym.make("CartPole-v1"),
            delay_steps=0
        )

        obs1, _ = original.reset(seed=42)
        obs2, _ = delayed.reset(seed=42)

        np.testing.assert_allclose(obs1, obs2)

        for action in [0, 1, 1, 0, 1]:

            result1 = original.step(action)
            result2 = delayed.step(action)

            np.testing.assert_allclose(
                result1[0], result2[0]
            )

            self.assertEqual(
                result1[1:4], result2[1:4]
            )

            self.assertEqual(
                result2[4]["executed_action"],
                action
            )

            if result1[2] or result1[3]:
                break

        original.close()
        delayed.close()


    def test_three_step_delay(self):

        env = ActionDelayWrapper(
            gym.make("CartPole-v1"),
            delay_steps=3
        )

        _, info = env.reset(seed=42)

        initial_actions = info["pending_actions"]
        selected_actions = [1, 0, 1, 0, 1, 1]

        expected = (
            initial_actions + selected_actions
        )[:len(selected_actions)]

        executed = []

        for action in selected_actions:

            _, _, terminated, truncated, info = (
                env.step(action)
            )

            executed.append(
                info["executed_action"]
            )

            self.assertEqual(
                len(info["pending_actions"]), 3
            )

            if terminated or truncated:
                break

        self.assertEqual(
            executed,
            expected[:len(executed)]
        )

        env.close()


    def test_reset_buffer(self):

        env = ActionDelayWrapper(
            gym.make("CartPole-v1"),
            delay_steps=3
        )

        _, info1 = env.reset(seed=42)

        env.step(1)
        env.step(0)

        _, info2 = env.reset(seed=42)

        self.assertEqual(
            info1["pending_actions"],
            info2["pending_actions"]
        )

        env.close()


if __name__ == "__main__":
    unittest.main()
