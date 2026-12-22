import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.common.param import args
from utils.env_vector_uav import VectorEnvUtil


class EvaluationObservationTest(unittest.TestCase):
    def test_local_observations_preserve_previous_frames_and_status(self):
        env = VectorEnvUtil.__new__(VectorEnvUtil)
        env._is_closed = True
        env.load_scenes = ['scene']
        env.batch = [{'seq_name': 'episode'}]
        state = SimpleNamespace(
            trajectory=[{'sensors': {'state': {'timestamp': i}}} for i in range(8)],
            raw_trajectory_info={'instruction': 'find target', 'trajectory_dir': 'episode'},
            is_end=True, oracle_success=True, is_collisioned=False,
        )
        first = np.full((2, 2, 3), 10, dtype=np.uint8)
        second = np.full((2, 2, 3), 20, dtype=np.uint8)
        with patch.object(args, 'run_type', 'eval'), patch.object(args, 'collect_type', 'dagger'):
            observations, states = env.get_obs([([first], [], state, [], [])])
            self.assertEqual(observations[0][1:], (True, False, True))
            self.assertEqual(len(observations[0][0]), 5)
            self.assertEqual(len(states[0].trajectory), 8)
            self.assertEqual(observations[0][0][-1]['instruction'], 'find target')
            next_observations, _ = env.get_obs([([second], [], states[0], [], [])])
            np.testing.assert_array_equal(observations[0][0][-1]['rgb'][0], first)
            np.testing.assert_array_equal(next_observations[0][0][-1]['rgb'][0], second)
            self.assertNotIn('rgb', state.trajectory[-1])


if __name__ == '__main__':
    unittest.main()
