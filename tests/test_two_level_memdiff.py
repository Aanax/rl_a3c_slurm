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
from agent import TwoLevelAgent
from trainer import two_level as train_two_level
from trainer import base as trainer_base

with patch.object(sys, 'argv', ['main.py', str(CONFIG_PATH), '1']):
    CONFIG_ARGS = runpy.run_path(str(ROOT / 'src/main.py'), run_name='config_preflight')['args']


class TwoLevelMemdiffTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.args = copy.deepcopy(CONFIG_ARGS)
        self.net = getattr(model, self.args.model_type)(4, SimpleNamespace(n=3), self.args)
        self.net.eval()
        self.agent = TwoLevelAgent(self.net, None, self.args, None)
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
        output = self.net(state, None, None, memory_state=self.agent.memory_state, option_index=0)
        self.agent.memory_state = output['memory_state']
        return output

    def _assert_same_memory(self, expected, agent=None):
        actual = (agent or self.agent).memory_state
        self.assertIs(actual, expected)
        for name, before in expected.items():
            after = actual[name]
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

    def test_forward_exposes_named_outputs_without_detaching_trainable_heads(self):
        heads = {
            'actor_linear': 'action_logits',
            'critic_linear': 'value',
            'critic_linear_intrinsic': 'value_intrinsic',
            'oracle1_head': 'oracle1_prediction',
            'actor_linear2': 'option_logits',
            'critic_linear2': 'value2',
            'critic_linear_intrinsic2': 'value_intrinsic2',
            'oracle2_head': 'oracle2_prediction',
        }
        emitted = {}
        for name, key in heads.items():
            def capture(module, inputs, output, key=key):
                emitted[key] = output
            self.hooks.append(getattr(self.net, name).register_forward_hook(capture))
        output = self._forward(self.previous)
        self.assertEqual(type(output), dict)
        self.assertEqual(set(output), set(heads.values()) | {'hx', 'cx', 'option', 's1', 's2', 'kl', 'memory_state'})
        for key, value in emitted.items():
            self.assertIs(output[key], value)
            self.assertTrue(output[key].requires_grad)
        self.assertEqual(output['option'].item(), 0)
        self.assertTrue(torch.equal(output['hx'], torch.zeros(1)))
        self.assertTrue(torch.equal(output['cx'], torch.zeros(1)))
        self.assertFalse(output['s1'].requires_grad)
        self.assertFalse(output['s2'].requires_grad)

    def _assert_inputs(self, output, previous=None):
        for level, feature_key, channels, names in (
            (1, 's1', 64, ('actor_linear', 'critic_linear', 'critic_linear_intrinsic', 'oracle1_head')),
            (2, 's2', 32, ('actor_linear2', 'critic_linear2', 'critic_linear_intrinsic2', 'oracle2_head')),
        ):
            shared = output[feature_key]
            expected = torch.zeros_like(shared) if previous is None else shared - previous[feature_key]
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
        self.assertEqual(tuple(second['oracle1_prediction'].shape), (1, 64, 4, 4))
        self.assertEqual(tuple(second['oracle2_prediction'].shape), (1, 32, 4, 4))

    def test_history_changes_every_head_input_with_identical_current_features(self):
        with torch.no_grad():
            self._forward(self.previous)
            first = self._forward(self.current)
            first_inputs = dict(self.inputs)
            self.agent.reset_memory()
            self._forward(self.previous + 2.0)
            second = self._forward(self.current)
        self.assertTrue(torch.equal(first['s1'], second['s1']))
        self.assertTrue(torch.equal(first['s2'], second['s2']))
        for name, old_input in first_inputs.items():
            with self.subTest(head=name):
                self.assertFalse(torch.equal(old_input, self.inputs[name]))

    def test_explicit_input_state_is_unchanged_and_keeps_within_rollout_gradients(self):
        self._forward(self.previous)
        prior = self.agent.memory_state
        saved = {name: value.detach().clone() if torch.is_tensor(value) else value
                 for name, value in prior.items()}
        tensor_ids = {name: value for name, value in prior.items() if torch.is_tensor(value)}
        prior['memdiff_sum'].retain_grad()
        output = self.net(self.current, None, None, memory_state=prior, option_index=0)
        self.assertIs(self.agent.memory_state, prior)
        self.assertIsNot(output['memory_state'], prior)
        self.assertEqual(set(prior), set(saved))
        for name, value in prior.items():
            if torch.is_tensor(value):
                self.assertIs(value, tensor_ids[name])
                self.assertTrue(torch.equal(value, saved[name]), name)
            else:
                self.assertEqual(value, saved[name], name)
        self.assertEqual(prior['memdiff_count'], 1)
        self.assertEqual(output['memory_state']['memdiff_count'], 2)
        self.assertTrue(output['memory_state']['memdiff_sum'].requires_grad)
        output['oracle1_prediction'].square().mean().backward()
        self.assertIsNotNone(prior['memdiff_sum'].grad)
        self.assertGreater(float(prior['memdiff_sum'].grad.abs().sum()), 0.0)

    def test_both_oracles_and_critics_have_finite_backward_gradients(self):
        self._forward(self.previous)
        output = self._forward(self.current)
        loss = sum(output[key].square().mean() for key in ('value', 'action_logits', 'oracle1_prediction',
                   'value_intrinsic', 'value2', 'option_logits', 'value_intrinsic2', 'oracle2_prediction'))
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
        self.agent.detach_memory()
        for value in self.agent.memory_state.values():
            if torch.is_tensor(value):
                self.assertFalse(value.requires_grad)
        self.agent.reset_memory()
        with torch.no_grad():
            after_reset = self._forward(self.current)
            self._assert_inputs(after_reset)

    def test_bootstrap_preserves_both_histories_even_after_forward_error(self):
        self.net.gamma_memory = 0.5
        self._forward(self.previous)
        memory = self.agent.memory_state
        player = SimpleNamespace(
            model=self.net, state=self.current.squeeze(0), hx=None, cx=None,
            actions2=[0], memory_state=self.agent.memory_state,
        )
        saved = {name: value.detach().clone() if torch.is_tensor(value) else value
                 for name, value in memory.items()}
        bootstrap = train_two_level.bootstrap_model(player)
        self._assert_same_memory(memory)
        self.assertEqual(set(memory), set(saved))
        for name, value in memory.items():
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(value, saved[name]), name)
            else:
                self.assertEqual(value, saved[name], name)
        actual = self._forward(self.current)
        for key in ('value', 'action_logits', 'oracle1_prediction', 'value_intrinsic', 'value2',
                    'option_logits', 'value_intrinsic2', 's1', 's2', 'oracle2_prediction'):
            self.assertTrue(torch.equal(bootstrap[key], actual[key]))
        memory = self.agent.memory_state
        player.memory_state = memory
        with patch.object(self.net.oracle1_head, 'forward', side_effect=RuntimeError('oracle failure')):
            with self.assertRaisesRegex(RuntimeError, 'oracle failure'):
                train_two_level.bootstrap_model(player)
        self._assert_same_memory(memory)
        self.assertIs(player.memory_state, memory)

    def test_finished_option_uses_pre_forward_history_and_restores_post_forward(self):
        self.net.gamma_memory = 0.5
        self._forward(self.previous)
        prior = self.agent.memory_state
        with torch.no_grad():
            expected = self._forward(self.current)
        self.agent.memory_state = prior
        real = self.net(self.current, None, None, memory_state=prior, option_index=1)
        self.agent.memory_state = real['memory_state']
        after_real_forward = self.agent.memory_state
        player = TwoLevelAgent(self.net, None, self.args, self.current.squeeze(0))
        player.memory_state = self.agent.memory_state
        player.option_end_values = [None]
        player.option_end_intrinsic = [None]
        player.option_end_oracle = [None]
        player._remember_finished_option(self.current, 0, prior)
        self._assert_same_memory(after_real_forward, player)
        for stored, key in (
            (player.option_end_values[-1], 'value'),
            (player.option_end_intrinsic[-1], 'value_intrinsic'),
            (player.option_end_oracle[-1], 'oracle1_prediction'),
        ):
            self.assertTrue(torch.equal(stored, expected[key]))
        with patch.object(self.net.oracle1_head, 'forward', side_effect=RuntimeError('oracle failure')):
            with self.assertRaisesRegex(RuntimeError, 'oracle failure'):
                player._remember_finished_option(self.current, 0, prior)
        self._assert_same_memory(after_real_forward, player)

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
        with patch.object(trainer_base, 'atari_env', return_value=Environment()):
            train_two_level.train(0, args, self.net, optimizer, {}, SimpleNamespace(value=0))
        for name in ('oracle1_head', 'oracle2_head', 'critic_linear_intrinsic', 'critic_linear_intrinsic2'):
            with self.subTest(head=name):
                gradient = getattr(self.net, name).weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all().item())
                self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
