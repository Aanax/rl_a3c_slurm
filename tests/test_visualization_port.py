import configparser
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import eval as evaluation
import draw_eval_gifs as drawing
import model


class _Env:
    observation_space = SimpleNamespace(shape=(4, 80, 80))
    action_space = SimpleNamespace(n=3)

    def reset(self):
        self.steps = 0
        return np.zeros((4, 80, 80), dtype=np.float32)

    def step(self, action):
        assert 0 <= action < 3
        self.steps += 1
        return np.ones((4, 80, 80), dtype=np.float32), 1.0, self.steps == 2, {}


class EvaluationCompatibilityTest(unittest.TestCase):
    def _parse(self, folder, values):
        config = configparser.ConfigParser()
        config['DEFAULT'] = values
        path = Path(folder) / 'run.ini'
        with path.open('w') as stream:
            config.write(stream)
        with patch.object(sys, 'argv', ['eval.py', '--config', str(path),
                                       '--model-path', str(Path(folder) / 'model.dat')]):
            return evaluation.parse_args()

    def test_routing_defaults_match_training(self):
        with tempfile.TemporaryDirectory() as folder:
            args = self._parse(folder, {})
        self.assertEqual(getattr(args, 'actor_input_mode', None), 'concat')
        self.assertEqual(getattr(args, 'critic_input_mode', None), 'shared')

    def test_real_ablation_checkpoints_load_without_optional_hierarchy_class(self):
        two_level_type = getattr(model, 'A3CRules2378OracleTwoLevel', None)
        if two_level_type is not None:
            self.addCleanup(setattr, model, 'A3CRules2378OracleTwoLevel', two_level_type)
            del model.A3CRules2378OracleTwoLevel
        self.assertFalse(hasattr(model, 'A3CRules2378OracleTwoLevel'))
        for name, mode, width in (
            ('A3CRules2378NoOracleNoSplitSharedDiff', 'concat_memdiff', 2048),
            ('A3CRules2378NoOracleNoSplitShared', 'shared', 1024),
        ):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as folder:
                env_config = Path(folder) / 'env.json'
                env_config.write_text(json.dumps({'Default': {}}))
                args = self._parse(folder, dict(model_type=name, actor_input_mode=mode,
                                               critic_input_mode=mode, gamma_memory='0',
                                               env_config=str(env_config)))
                self.assertEqual(getattr(args, 'actor_input_mode', None), mode)
                self.assertEqual(getattr(args, 'critic_input_mode', None), mode)
                source = getattr(model, name)(4, _Env.action_space, args)
                torch.save(source.state_dict(), args.model_path)
                with patch.object(evaluation, 'atari_env', return_value=_Env()):
                    loaded, env = evaluation.load_model_and_env(args)
                self.assertEqual(loaded.critic_linear.in_features, width)
                for key, value in source.state_dict().items():
                    self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)
                data = evaluation.run_evaluation(loaded, env, args)[0]
                self.assertEqual(data['Q11s'].shape, (2, 3))
                self.assertEqual(data['Vs'].shape, (2, 1))
                self.assertNotIn('Q22s', data)
                self.assertNotIn('Vs_intrinsic', data)
                self.assertNotIn('x_restoreds', data)

    def test_full_model_intrinsic_values_and_memory_weights_reset(self):
        args = SimpleNamespace(actor_input_mode='concat_memdiff', critic_input_mode='concat_memdiff',
                               gamma_memory=0.0, gpu_id=-1, num_episodes=2,
                               max_episode_length=2, render=False, render_freq=1)
        net = model.A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic(4, _Env.action_space, args)
        net.critic_linear_intrinsic.weight.data.zero_()
        net.critic_linear_intrinsic.bias.data.fill_(2.5)
        legacy_memory = SimpleNamespace(memdiff_sum=torch.ones(1, 64, 4, 4),
                                        memdiff_count=9, memdiff_w=99.0, memdiff_w_prev=55.0)
        evaluation._reset_model_memory(legacy_memory)
        self.assertIsNone(legacy_memory.memdiff_sum)
        self.assertEqual((legacy_memory.memdiff_count, legacy_memory.memdiff_w,
                          legacy_memory.memdiff_w_prev), (0, 0.0, 1.0))
        states_seen, states_returned = [], []
        forward = net.forward

        def record_forward(*inputs, **kwargs):
            states_seen.append(kwargs['memory_state'])
            output = forward(*inputs, **kwargs)
            states_returned.append(output['memory_state'])
            return output

        with patch.object(net, 'forward', side_effect=record_forward):
            episodes = evaluation.run_evaluation(net, _Env(), args)
        for episode in episodes:
            self.assertIn('Vs_intrinsic', episode)
            np.testing.assert_array_equal(episode['Vs_intrinsic'], np.full((2, 1), 2.5))
            self.assertEqual(episode['x_restoreds'].shape, (2, 64, 4, 4))
            self.assertNotIn('Vs_intrinsic2', episode)
        self.assertEqual(states_seen[0], {})
        self.assertEqual(states_seen[2], {})
        for state in (states_returned[1], states_returned[3]):
            self.assertEqual((state['memdiff_count'], state['memdiff_w'],
                              state['memdiff_w_prev']), (2, 1.0, 1.0))
        self.assertFalse(hasattr(net, 'memdiff_sum'))


class VisualizationPanelsTest(unittest.TestCase):
    def test_selection_omits_missing_hierarchy_and_keeps_raw_logits(self):
        self.assertTrue(hasattr(drawing, 'build_available_panels'))
        logits = np.array([[2.0, -3.0, 0.5], [4.0, 1.0, -2.0]])
        panels = drawing.build_available_panels({'Q_int': logits, 'action': np.array([[0], [2]])})
        self.assertEqual(set(panels), {'logits1', 'action'})
        selected = drawing.select_panels(panels, ['beta2', 'option2', 'logits1', 'action'])
        self.assertEqual(list(selected), ['logits1 (level1)', 'action (chosen)'])
        np.testing.assert_array_equal(selected['logits1 (level1)']['value'], logits)
        self.assertEqual(drawing.normalize_panel_names(['q11', 'option']), ['logits1', 'option2'])
        with self.assertRaises(ValueError):
            drawing.normalize_panel_names(['unknown'])

    def test_optional_metrics_load_and_intrinsic_plot_keeps_reward(self):
        with tempfile.TemporaryDirectory() as folder:
            arrays = {'Vs': np.array([[1.], [2.]]), 'Vs_intrinsic': np.array([[3.], [4.]]),
                      'Vs_intrinsic2': np.array([[5.], [6.]]), 'oos': np.array([[0], [1]]),
                      'rewards': np.array([0., 1.]), 'beta2s': np.array([.25, .75])}
            for key, value in arrays.items():
                np.save(str(Path(folder) / ('model_' + key + '.npy')), value)
            data = drawing.load_eval_data('eval', folder)
        self.assertIn('Vs_intrinsic', data)
        self.assertIn('Vs_intrinsic2', data)
        self.assertIn('option', data)
        self.assertIn('beta2', data)
        panels = drawing._critic_values_dict(data)
        np.testing.assert_array_equal(panels['intrinsic']['value'], [[3., 5.], [4., 6.]])
        np.testing.assert_array_equal(panels['external']['value'], [[1.], [2.]])
        np.testing.assert_array_equal(panels['reward']['value'], [0., 1.])
        legacy = drawing._critic_values_dict({'Vs': arrays['Vs'], 'rewards': arrays['rewards']})
        self.assertEqual(set(legacy), {'external', 'reward'})

    def test_legacy_output_paths_and_restored_support(self):
        data = {'frames': np.zeros((1, 1, 4, 4)), 'Q_int': np.array([[1., 2., 3.]]),
                'action': np.array([[1]]), 'Vs': np.array([[.5]]), 'rewards': np.array([1.]),
                'x_restoreds': np.ones((1, 1, 4, 4))}
        written = []
        def save(path, frames, fps):
            self.assertGreater(len(frames), 0)
            written.append(Path(path).name)
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(drawing.imageio, 'mimsave', side_effect=save):
                drawing.create_action_gif(data, 'eval', folder, stop_idx=1)
                drawing.create_values_gif(data, 'eval', folder, stop_idx=1)
                drawing.create_restored_gif(data, 'eval', folder, stop_idx=1)
        self.assertEqual(written, ['actions.mp4', 'VS_short.mp4', 'x_restoreds.mp4'])

    def test_short_episode_uses_default_frame_range(self):
        for count in (2, 0):
            with self.subTest(frames=count):
                data = {'frames': np.zeros((count, 1, 4, 4)),
                        'Q_int': np.array([[1., 2.], [2., 1.]])[:count],
                        'action': np.array([[0], [1]])[:count],
                        'Vs': np.array([[.5], [.75]])[:count],
                        'rewards': np.array([0., 1.])[:count],
                        'x_restoreds': np.ones((count, 1, 4, 4))}
                written = []
                def save(path, frames, fps):
                    written.append((Path(path).name, len(frames)))
                with tempfile.TemporaryDirectory() as folder:
                    with patch.object(drawing.imageio, 'mimsave', side_effect=save):
                        drawing.create_action_gif(data, 'eval', folder)
                        drawing.create_values_gif(data, 'eval', folder)
                        drawing.create_restored_gif(data, 'eval', folder)
                expected = [(name, count) for name in ('actions.mp4', 'VS_short.mp4', 'x_restoreds.mp4')]
                self.assertEqual(written, expected if count else [])

    def test_restored_empty_range_does_not_write(self):
        data = {'frames': np.zeros((2, 1, 4, 4)), 'x_restoreds': np.ones((1, 1, 4, 4))}
        for start in (3, 1):
            with self.subTest(start=start), tempfile.TemporaryDirectory() as folder:
                def save(path, frames, fps):
                    self.assertGreater(len(frames), 0, 'empty sequence sent to video writer')
                with patch.object(drawing.imageio, 'mimsave', side_effect=save):
                    result = drawing.create_restored_gif(data, 'eval', folder, start_idx=start, stop_idx=-1)
                self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()
