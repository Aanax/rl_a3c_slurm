import copy
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs/run_config_oracle_two_level_memdiff_both_32workers_memory_0_20261124.ini'
sys.path.insert(0, str(ROOT / 'src'))
import model
from player_util import Agent
import train_two_level

with patch.object(sys, 'argv', ['main.py', str(CONFIG_PATH), '1']):
    CONFIG_ARGS = runpy.run_path(str(ROOT / 'src/main.py'), run_name='config_preflight')['args']


class TwoLevelMemdiffTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.args = copy.deepcopy(CONFIG_ARGS)
        self.net = getattr(model, self.args.model_type)(4, SimpleNamespace(n=3), self.args)
        self.net.eval()
        self.inputs = {}
        self.hooks = []
        for name in (
            'actor_linear', 'critic_linear', 'critic_linear_intrinsic', 'oracle1_head',
            'actor_linear2', 'critic_linear2', 'critic_linear_intrinsic2', 'oracle2_head',
        ):
            def capture(module, inputs, name=name):
                self.inputs[name] = inputs[0].detach().clone()
            self.hooks.append(getattr(self.net, name).register_forward_pre_hook(capture))
        self.previous = torch.randn(1, 4, 80, 80)
        self.current = torch.randn(1, 4, 80, 80)

    def tearDown(self):
        for hook in self.hooks:
            hook.remove()

    def _forward(self, state):
        return self.net(state, None, None, option_index=0)

    def _assert_same_memory(self, expected):
        actual = self.net.get_memory_state()
        self.assertEqual(len(actual), len(expected))
        for before, after in zip(expected, actual):
            if torch.is_tensor(before):
                self.assertIs(after, before)
            else:
                self.assertEqual(after, before)

    def test_exact_config_enables_memory_oracles_and_intrinsic_critics(self):
        self.assertEqual(self.args.actor_input_mode, 'concat_memdiff')
        self.assertEqual(self.args.critic_input_mode, 'concat_memdiff')
        self.assertEqual(self.args.gamma_memory, 0.0)
        self.assertGreater(self.args.w_restoration_loss, 0.0)
        self.assertLess(self.args.gamma, 1.0)
        self.assertLess(self.args.gamma2, 1.0)
        self.assertEqual(self.args.parallel_id, 1)
        self.assertIs(type(self.net), model.A3CRules2378OracleTwoLevel)

    def _assert_inputs(self, output, previous=None):
        for level, feature_index, channels, names in (
            (1, 10, 64, ('actor_linear', 'critic_linear', 'critic_linear_intrinsic', 'oracle1_head')),
            (2, 11, 32, ('actor_linear2', 'critic_linear2', 'critic_linear_intrinsic2', 'oracle2_head')),
        ):
            shared = output[feature_index]
            expected = torch.zeros_like(shared) if previous is None else shared - previous[feature_index]
            for name in names:
                with self.subTest(level=level, head=name):
                    routed = self.inputs[name]
                    if routed.dim() == 2:
                        routed = routed[:, :2 * channels * 16].reshape(1, 2 * channels, 4, 4)
                    else:
                        routed = routed[:, :2 * channels]
                    self.assertEqual(tuple(routed.shape), (1, 2 * channels, 4, 4))
                    self.assertTrue(torch.allclose(routed[:, :channels], shared))
                    self.assertTrue(torch.allclose(routed[:, channels:], expected))

    def test_every_head_uses_its_level_memory_and_original_oracle_targets(self):
        with torch.no_grad():
            first = self._forward(self.previous)
            self._assert_inputs(first)
            second = self._forward(self.current)
            self._assert_inputs(second, first)
        self.assertEqual(tuple(second[4].shape), (1, 64, 4, 4))
        self.assertEqual(tuple(second[12].shape), (1, 32, 4, 4))

    def test_history_changes_every_head_input_with_identical_current_features(self):
        with torch.no_grad():
            self._forward(self.previous)
            first = self._forward(self.current)
            first_inputs = dict(self.inputs)
            self.net.reset_memory()
            self._forward(self.previous + 2.0)
            second = self._forward(self.current)
        self.assertTrue(torch.equal(first[10], second[10]))
        self.assertTrue(torch.equal(first[11], second[11]))
        for name, old_input in first_inputs.items():
            with self.subTest(head=name):
                self.assertFalse(torch.equal(old_input, self.inputs[name]))

    def test_both_oracles_and_critics_have_finite_backward_gradients(self):
        self._forward(self.previous)
        output = self._forward(self.current)
        loss = sum(output[index].square().mean() for index in (0, 1, 4, 5, 6, 7, 9, 12))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for name in self.inputs:
            with self.subTest(head=name):
                gradient = getattr(self.net, name).weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all().item())
                self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_reset_and_detach_cover_both_histories(self):
        self._forward(self.previous)
        self._forward(self.current)
        self.net.detach_memory()
        for value in self.net.get_memory_state():
            if torch.is_tensor(value):
                self.assertFalse(value.requires_grad)
        self.net.reset_memory()
        with torch.no_grad():
            after_reset = self._forward(self.current)
            self._assert_inputs(after_reset)

    def test_bootstrap_preserves_both_histories_even_after_forward_error(self):
        self.net.gamma_memory = 0.5
        self._forward(self.previous)
        memory = self.net.get_memory_state()
        player = SimpleNamespace(
            model=self.net, state=self.current.squeeze(0), hx=None, cx=None,
            actions2=[0],
        )
        bootstrap = train_two_level.bootstrap_model(player)
        self._assert_same_memory(memory)
        actual = self._forward(self.current)
        for index in (0, 1, 4, 5, 6, 7, 9, 10, 11, 12):
            self.assertTrue(torch.equal(bootstrap[index], actual[index]))
        memory = self.net.get_memory_state()
        with patch.object(self.net.oracle1_head, 'forward', side_effect=RuntimeError('oracle failure')):
            with self.assertRaisesRegex(RuntimeError, 'oracle failure'):
                train_two_level.bootstrap_model(player)
        self._assert_same_memory(memory)

    def test_finished_option_uses_pre_forward_history_and_restores_post_forward(self):
        self.net.gamma_memory = 0.5
        self._forward(self.previous)
        prior = self.net.get_memory_state()
        with torch.no_grad():
            expected = self._forward(self.current)
        self.net.set_memory_state(prior)
        self.net(self.current, None, None, option_index=1)
        after_real_forward = self.net.get_memory_state()
        player = Agent(self.net, None, self.args, self.current.squeeze(0))
        player.option_end_values = [None]
        player.option_end_intrinsic = [None]
        player.option_end_oracle = [None]
        player._remember_finished_option(self.current, 0, prior)
        self._assert_same_memory(after_real_forward)
        for stored, index in (
            (player.option_end_values[-1], 0),
            (player.option_end_intrinsic[-1], 5),
            (player.option_end_oracle[-1], 4),
        ):
            self.assertTrue(torch.equal(stored, expected[index]))
        with patch.object(self.net.oracle1_head, 'forward', side_effect=RuntimeError('oracle failure')):
            with self.assertRaisesRegex(RuntimeError, 'oracle failure'):
                player._remember_finished_option(self.current, 0, prior)
        self._assert_same_memory(after_real_forward)

    def test_real_training_loop_trains_both_oracles_and_both_intrinsic_critics(self):
        class Environment:
            observation_space = SimpleNamespace(shape=(4, 80, 80))
            action_space = SimpleNamespace(n=3)

            def seed(self, seed):
                self.random = np.random.RandomState(seed)

            def reset(self):
                return self.random.standard_normal(self.observation_space.shape).astype(np.float32)

            def step(self, action):
                return self.reset(), 1.0, False, {}

        args = copy.deepcopy(self.args)
        args.num_steps = 3
        args.total_steps_stop = 0
        args.monitor_s = args.monitor_losses = args.monitor_cosine_const = False
        optimizer = torch.optim.SGD(self.net.parameters(), lr=0.0)
        with patch.object(train_two_level, 'atari_env', return_value=Environment()):
            train_two_level.train(0, args, self.net, optimizer, {}, SimpleNamespace(value=0))
        for name in ('oracle1_head', 'oracle2_head', 'critic_linear_intrinsic', 'critic_linear_intrinsic2'):
            with self.subTest(head=name):
                gradient = getattr(self.net, name).weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all().item())
                self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
