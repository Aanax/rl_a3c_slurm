"""Checks for the two-level oracle model with memory.

Run from the repository root:
    python -m unittest discover tests
"""
import csv
import configparser
import os
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# gym and setproctitle are only needed on the cluster. Stub them when missing.
if "gym" not in sys.modules:
    try:
        import gym  # noqa: F401
    except ImportError:
        gym_stub = types.ModuleType("gym")
        gym_stub.__version__ = "stub"
        gym_stub.ObservationWrapper = object
        gym_stub.Wrapper = object
        spaces = types.ModuleType("gym.spaces")
        box = types.ModuleType("gym.spaces.box")
        box.Box = object
        sys.modules.update({"gym": gym_stub, "gym.spaces": spaces, "gym.spaces.box": box})
try:
    import setproctitle  # noqa: F401
except ImportError:
    stub = types.ModuleType("setproctitle")
    stub.setproctitle = lambda name: None
    sys.modules["setproctitle"] = stub

import model
import models
import eval as eval_module
import train as train_module
from trainer import base as trainer_base
from trainer.two_level import bootstrap_model
from loss.two_level import compute_losses, option_activation_returns
from player_util import Agent
from shared_optim import SharedAdam


NUM_ACTIONS = 6


def make_args(**overrides):
    args = SimpleNamespace(
        experiment_name="unit_test", env="FakeGame", seed=1, total_steps_stop=10**9,
        log_dir="", lr=1e-3, num_steps=8, entropy_coef=0.0,
        gamma=0.875, gamma_oracle=0.0, gamma_memory=0.875, num_options=2,
        gamma2=0.984375, gamma_oracle2=0.75, gamma_memory2=0.5,
        w_restoration_loss=1.0, monitor_s_save_interval=40,
        model_type='A3CRules2378OracleTwoLevel',
        gpu_ids=[-1], optimizer='Adam', amsgrad=False, distributed_step_size=[],
        hidden_size=512, save_model_steps=0, monitor_s=True,
        monitor_losses=True, monitor_cosine_const=True,
        actor_input_mode='concat_memdiff', critic_input_mode='concat_memdiff',
        use_rmsnorm=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class FakeGame:
    """Random 1x80x80 frames, a reward now and then, a lost life every `life_length` steps."""

    def __init__(self, life_length=20):
        self.observation_space = SimpleNamespace(shape=(1, 80, 80))
        self.action_space = SimpleNamespace(n=NUM_ACTIONS)
        self.life_length = life_length
        self.t = 0
        self.rng = np.random.RandomState(0)

    def seed(self, seed):
        self.rng = np.random.RandomState(seed)

    def reset(self):
        self.t = 0
        return self.rng.randn(1, 80, 80).astype(np.float32)

    def step(self, action):
        self.t += 1
        reward = 1.0 if self.rng.rand() < 0.1 else 0.0
        done = self.t >= self.life_length
        return self.rng.randn(1, 80, 80).astype(np.float32), reward, done, {}


def frame():
    return torch.randn(1, 1, 80, 80)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = model.A3CRules2378OracleTwoLevel(
            1, SimpleNamespace(n=NUM_ACTIONS), make_args(num_options=3)
        )

    def test_output_shapes(self):
        out = self.net(frame(), None, None)
        self.assertEqual(out['action_logits'].shape, (1, NUM_ACTIONS))
        self.assertEqual(out['option_logits'].shape, (1, 3))
        for key in ['value', 'value_intrinsic', 'value2', 'value_intrinsic2']:
            self.assertEqual(out[key].shape, (1, 1), key)
        self.assertEqual(out['option'].shape, (1, 1))
        self.assertEqual(out['s1'].shape, (1, 64, 4, 4))
        self.assertEqual(out['s2'].shape, (1, 32, 4, 4))
        self.assertEqual(out['oracle1_prediction'].shape, (1, 64, 4, 4))
        self.assertEqual(out['oracle2_prediction'].shape, (1, 32, 4, 4))
        state = out['memory_state']
        self.assertEqual(state['memdiff_sum'].shape, (1, 64, 4, 4))
        self.assertEqual(state['memdiff2_sum'].shape, (1, 32, 4, 4))
        self.assertEqual(state['memdiff_count'], 1)
        self.assertEqual(state['memdiff2_count'], 1)

    def test_no_memory_equals_zero_change(self):
        x = frame()
        stored = self.net(x, None, None, option_index=1)
        a = self.net(x, None, None, option_index=1)
        # One stored frame equal to the current s1: the weight sum is 1, so memory is zero.
        b = self.net(x, None, None, memory_state=stored['memory_state'], option_index=1)
        self.assertTrue(torch.allclose(a['value'], b['value']))
        self.assertTrue(torch.allclose(a['action_logits'], b['action_logits']))

    def test_normalized_memory_divides_by_the_weight_sum(self):
        s0 = torch.ones(1, 64, 4, 4)
        s1 = torch.ones(1, 64, 4, 4) * 3
        s2 = torch.ones(1, 64, 4, 4) * 7
        gamma = 0.5
        self.net.gamma_memory = gamma

        norm0, _, state0 = self.net._memory_diffs(s0, {})
        sum0, count0 = state0['memdiff_sum'], state0['memdiff_count']
        self.assertTrue(torch.all(norm0 == 0))
        self.assertTrue(torch.equal(sum0, s0))
        self.assertEqual(count0, 1)

        norm1, _, state1 = self.net._memory_diffs(s1, state0)
        sum1, count1 = state1['memdiff_sum'], state1['memdiff_count']
        self.assertTrue(torch.allclose(norm1, s1 - s0))
        self.assertTrue(torch.allclose(sum1, s1 + gamma * s0))
        self.assertEqual(count1, 2)

        norm2, _, _ = self.net._memory_diffs(s2, state1)
        self.assertTrue(torch.allclose(norm2, s2 - sum1 / (1.0 + gamma)))

    def test_memory_changes_level1_but_not_level2(self):
        x = frame()
        a = self.net(x, None, None, option_index=0)
        state = dict(memdiff_sum=torch.randn(1, 64, 4, 4), memdiff_count=4,
                     memdiff_w=sum(self.net.gamma_memory ** j for j in range(4)),
                     memdiff_w_prev=sum(self.net.gamma_memory ** j for j in range(3)))
        b = self.net(x, None, None, memory_state=state, option_index=0)
        self.assertFalse(torch.allclose(a['value'], b['value']))
        self.assertFalse(torch.allclose(a['oracle1_prediction'], b['oracle1_prediction']))
        self.assertTrue(torch.allclose(a['option_logits'], b['option_logits']))
        self.assertTrue(torch.allclose(a['value2'], b['value2']))

    def test_level2_memory_changes_level2_only(self):
        x = frame()
        a = self.net(x, None, None, option_index=0)
        b = self.net(
            x, None, None, option_index=0,
            memory_state=dict(
                memdiff2_sum=torch.randn(1, 32, 4, 4), memdiff2_count=4,
                memdiff2_w=sum(self.net.gamma_memory2 ** j for j in range(4)),
                memdiff2_w_prev=sum(self.net.gamma_memory2 ** j for j in range(3)),
            ),
        )
        self.assertFalse(torch.allclose(a['option_logits'], b['option_logits']))
        self.assertFalse(torch.allclose(a['value2'], b['value2']))
        self.assertFalse(torch.allclose(a['value_intrinsic2'], b['value_intrinsic2']))
        self.assertFalse(torch.allclose(a['oracle2_prediction'], b['oracle2_prediction']))
        self.assertTrue(torch.allclose(a['action_logits'], b['action_logits']))
        self.assertTrue(torch.allclose(a['value'], b['value']))
        self.assertTrue(torch.allclose(a['oracle1_prediction'], b['oracle1_prediction']))

    def test_option_is_used_and_changes_level1(self):
        x = frame()
        a = self.net(x, None, None, option_index=0)
        b = self.net(x, None, None, option_index=2)
        self.assertEqual(a['option'].item(), 0)
        self.assertEqual(b['option'].item(), 2)
        self.assertFalse(torch.allclose(a['action_logits'], b['action_logits']))

    def test_eval_mode_picks_most_likely_option(self):
        self.net.eval()
        x = frame()
        out = self.net(x, None, None)
        self.assertEqual(out['option'].item(), out['option_logits'].argmax().item())

    def test_memory_gradient_reaches_every_stored_frame(self):
        x1 = frame().requires_grad_(True)
        x2 = frame().requires_grad_(True)
        x3 = frame().requires_grad_(True)
        first = self.net(x1, None, None, option_index=0)
        second = self.net(x2, None, None, memory_state=first['memory_state'], option_index=0)
        third = self.net(x3, None, None, memory_state=second['memory_state'], option_index=0)
        third['value'].sum().backward()
        for past in (x1, x2, x3):
            self.assertIsNotNone(past.grad)
            self.assertGreater(past.grad.abs().sum().item(), 0.0)

    def test_level2_memory_gradient_reaches_every_stored_frame(self):
        x1 = frame().requires_grad_(True)
        x2 = frame().requires_grad_(True)
        x3 = frame().requires_grad_(True)
        first = self.net(x1, None, None, option_index=0)
        second = self.net(
            x2, None, None, option_index=0,
            memory_state={name: value for name, value in first['memory_state'].items()
                          if name.startswith('memdiff2_')},
        )
        third = self.net(
            x3, None, None, option_index=0,
            memory_state={name: value for name, value in second['memory_state'].items()
                          if name.startswith('memdiff2_')},
        )
        third['value2'].sum().backward()
        for past in (x1, x2, x3):
            self.assertIsNotNone(past.grad)
            self.assertGreater(past.grad.abs().sum().item(), 0.0)


class NonCompositeCriticsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = model.A3CRules2378OracleTwoLevelNonCompositeCritics(
            1, SimpleNamespace(n=NUM_ACTIONS), make_args(num_options=3),
        )

    def test_training_and_eval_parse_non_composite_critic_config(self):
        for model_type in (type(self.net).__name__, 'A3CRules2378OracleTwoLevelNonCompositeCriticsL1'):
            with self.subTest(model_type=model_type):
                self._check_training_and_eval_config(model_type)

    def _check_training_and_eval_config(self, model_type):
        root = Path(__file__).resolve().parents[1]
        config = configparser.ConfigParser()
        config.read(root / 'configs/run_config_oracle_two_level_memdiff_both_previous_level_gamma_20261206.ini')
        config['DEFAULT']['model_type'] = model_type
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / 'non_composite_critics.ini'
            with config_path.open('w') as stream:
                config.write(stream)
            with patch.object(sys, 'argv', ['main.py', str(config_path)]):
                training = runpy.run_path(str(root / 'src/main.py'))['args']
            with patch.object(sys, 'argv', ['eval.py', '--config', str(config_path),
                                            '--model-path', 'unused.dat']):
                evaluation = eval_module.parse_args()
        for args in (training, evaluation):
            self.assertEqual(args.model_type, model_type)
            self.assertEqual(args.num_options, config['DEFAULT'].getint('num_options'))
            self.assertEqual(args.gamma_memory2, config['DEFAULT'].getfloat('gamma_memory2'))
        self.assertEqual(training.gamma2, config['DEFAULT'].getfloat('gamma2'))

    def test_batched_values_select_l1_option_and_average_l2(self):
        for head in (self.net.critic_linear, self.net.critic_linear_intrinsic):
            with torch.no_grad():
                head.weight.zero_()
                head.bias.copy_(torch.tensor([10., 20., 30.]))
        output = self.net(torch.randn(3, 1, 80, 80), None, None,
                          option_index=torch.tensor([[2], [0], [1]]))
        for key in ('value', 'value_intrinsic'):
            self.assertTrue(torch.equal(output[key], torch.tensor([[30.], [10.], [20.]])))
        probs = torch.softmax(output['option_logits'], dim=1)
        for key in ('value2', 'value_intrinsic2'):
            self.assertEqual(output['option_' + key].shape, (3, 3))
            self.assertEqual(output[key].shape, (3, 1))
            expected = (output['option_' + key] * probs).sum(1, keepdim=True)
            self.assertTrue(torch.allclose(output[key], expected))
        (output['value'] + output['value2']).sum().backward()
        self.assertIsNone(self.net.actor_linear.weight.grad)
        self.assertIsNone(self.net.actor_linear2.weight.grad)

    def test_only_selected_critic_heads_receive_gradients(self):
        args = make_args(num_options=3, model_type=type(self.net).__name__)
        player = Agent(self.net, FakeGame(), args, None)
        output = self.net(frame(), None, None, option_index=1)
        player._record_policy(output, frame(), {})
        loss = output['value'].sum() + output['value_intrinsic'].sum()
        loss = loss + sum(values[0].sum() for values in player.option_values.values())
        loss.backward()
        for name in ('critic_linear', 'critic_linear_intrinsic',
                     'critic_linear2', 'critic_linear_intrinsic2'):
            head = getattr(self.net, name)
            expected = torch.zeros_like(head.bias)
            expected[1] = 1.
            self.assertTrue(torch.equal(head.bias.grad, expected))
            other = [0, 2]
            self.assertEqual(head.weight.grad[other].abs().sum().item(), 0.)
            self.assertGreater(head.weight.grad[1].abs().sum().item(), 0.)
        self.assertIsNone(self.net.actor_linear.weight.grad)
        self.assertIsNone(self.net.actor_linear2.weight.grad)

    def test_l1_heads_have_independent_feature_weights_without_option_inputs(self):
        actor = torch.zeros(3, self.net._actor_branch_channels() * 16)
        critic = torch.zeros(3, self.net._critic_branch_channels() * 16)
        actor[:, 0] = 5.
        critic[:, 0] = 3.
        for head in (self.net.critic_linear, self.net.critic_linear_intrinsic):
            with torch.no_grad():
                head.weight.zero_()
                head.weight[:, 0] = torch.tensor([1., 2., 4.])
                head.bias.zero_()
        external, intrinsic = self.net._level1_values(
            actor, critic, None, torch.tensor([[2], [0], [1]]),
        )
        self.assertTrue(torch.equal(external, torch.tensor([[12.], [3.], [6.]])))
        self.assertTrue(torch.equal(intrinsic, torch.tensor([[20.], [5.], [10.]])))

    def test_marginal_value_averages_all_option_heads(self):
        x = frame()
        outputs = [self.net(x, None, None, option_index=i) for i in range(3)]
        probs = torch.softmax(outputs[0]['option_logits'], dim=1)
        expected = (torch.cat([out['value'] for out in outputs], dim=1) * probs).sum(1, keepdim=True)
        self.net(x, None, None, option_index=0, marginal_external=True)
        self.assertTrue(torch.allclose(self.net.marginal_external_value, expected))
        self.assertFalse(self.net.marginal_external_value.requires_grad)

    def test_critic_regression_uses_l1_values_and_selected_l2_q(self):
        args = make_args(num_options=3, model_type=type(self.net).__name__)
        env = FakeGame(life_length=1)
        player = Agent(self.net, env, args, torch.from_numpy(env.reset()).float())
        player.action_train()
        reward = player.rewards[0]
        selected = {'value2': (1. - args.gamma) * reward, 'value_intrinsic2': 0.}
        for key, target in selected.items():
            player.option_values[key] = [torch.tensor([[target]], requires_grad=True)]
        player.values[0] = torch.tensor([[reward]], requires_grad=True)
        player.values_intrinsic[0] = torch.tensor([[0.]], requires_grad=True)
        for values in (player.values2, player.values_intrinsic2):
            values[0] = torch.tensor([[100.]], requires_grad=True)
        for values in (player.values, player.values2, player.values_intrinsic, player.values_intrinsic2):
            values.append(torch.zeros(1, 1))
        losses = compute_losses(args, player, torch.zeros(1, 1), None, None)
        self.assertEqual(losses[2].item(), 0.)
        self.assertEqual(losses[3].item(), 0.)

    def test_option_end_and_batch_tail_use_finished_option_values(self):
        args = make_args(num_options=3, model_type=type(self.net).__name__)
        env = FakeGame()
        player = Agent(None, env, args, None)
        player.model = self.net
        player.state = torch.from_numpy(env.reset()).float()
        player.actions2 = [torch.tensor([[2]])]
        player.option_end_values = [None]
        player.option_end_intrinsic = [None]
        player.option_end_oracle = [None]
        for head in (self.net.critic_linear, self.net.critic_linear_intrinsic):
            with torch.no_grad():
                head.weight.zero_()
                head.bias.copy_(torch.tensor([10., 20., 30.]))
        with torch.no_grad():
            self.net.actor_linear.weight.zero_()
            self.net.actor_linear.bias.zero_()
        player._remember_finished_option(player.state.unsqueeze(0), player.actions2[-1], {})
        tail = bootstrap_model(player)
        for value in (player.option_end_values[-1], player.option_end_intrinsic[-1],
                      tail['value'], tail['value_intrinsic']):
            self.assertEqual(value.item(), 30.)
        self.assertEqual(player.memory_state, {})
        self.assertEqual(self.net.s_values, [])


class NonCompositeCriticsL1Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.args = make_args(model_type='A3CRules2378OracleTwoLevelNonCompositeCriticsL1')
        self.net = model.A3CRules2378OracleTwoLevelNonCompositeCriticsL1(
            1, SimpleNamespace(n=NUM_ACTIONS), self.args,
        )

    def test_scalar_l2_shapes_and_critic_gradients(self):
        x = frame()
        output = self.net(x, None, None, option_index=1)
        other = self.net(x, None, None, option_index=0)
        self.assertEqual(output['option_logits'].shape, (1, 2))
        for key in ('value', 'value_intrinsic', 'value2', 'value_intrinsic2'):
            self.assertEqual(output[key].shape, (1, 1))
        for key in ('value2', 'value_intrinsic2'):
            self.assertNotIn('option_' + key, output)
            self.assertTrue(torch.equal(output[key], other[key]))
        sum(output[key] for key in ('value', 'value_intrinsic', 'value2', 'value_intrinsic2')).sum().backward()
        for name in ('critic_linear', 'critic_linear_intrinsic'):
            head = getattr(self.net, name)
            self.assertTrue(torch.equal(head.bias.grad, torch.tensor([0., 1.])))
            self.assertEqual(head.weight.grad[0].abs().sum().item(), 0.)
            self.assertGreater(head.weight.grad[1].abs().sum().item(), 0.)
        for name in ('critic_linear2', 'critic_linear_intrinsic2'):
            head = getattr(self.net, name)
            self.assertEqual(head.out_features, 1)
            self.assertTrue(torch.equal(head.bias.grad, torch.ones(1)))
            self.assertGreater(head.weight.grad.abs().sum().item(), 0.)
        self.assertIsNone(self.net.actor_linear.weight.grad)
        self.assertIsNone(self.net.actor_linear2.weight.grad)

    def test_all_option_values_share_one_head_call_with_selected_values(self):
        prior = self.net(frame(), None, None, option_index=0)['memory_state']
        x = frame()
        for option in (0, 1):
            with patch.object(self.net.critic_linear, 'forward', wraps=self.net.critic_linear.forward) as external, \
                    patch.object(self.net.critic_linear_intrinsic, 'forward', wraps=self.net.critic_linear_intrinsic.forward) as intrinsic:
                output = self.net(x, None, None, memory_state=prior, option_index=option)
            self.assertEqual(external.call_count, 1)
            self.assertEqual(intrinsic.call_count, 1)
            for key, vector in (('value', 'values_by_option'),
                                 ('value_intrinsic', 'values_intrinsic_by_option')):
                self.assertEqual(output[vector].shape, (1, 2))
                self.assertTrue(torch.equal(output[key], output[vector][:, option:option + 1]))
            self.assertEqual(output['memory_state']['memdiff_count'], prior['memdiff_count'] + 1)

    def test_l1_gathers_independent_heads_and_marginal_value(self):
        for head in (self.net.critic_linear, self.net.critic_linear_intrinsic):
            with torch.no_grad():
                head.weight.zero_()
                head.bias.copy_(torch.tensor([10., 20.]))
        output = self.net(torch.randn(2, 1, 80, 80), None, None,
                          option_index=torch.tensor([[1], [0]]), marginal_external=True)
        for key in ('value', 'value_intrinsic'):
            self.assertTrue(torch.equal(output[key], torch.tensor([[20.], [10.]])))
        expected = (torch.softmax(output['option_logits'], dim=1)
                    * torch.tensor([[10., 20.]])).sum(1, keepdim=True)
        self.assertTrue(torch.allclose(self.net.marginal_external_value, expected))

    def test_scalar_l2_loss_fallback(self):
        env = FakeGame(life_length=1)
        player = Agent(self.net, env, self.args, torch.from_numpy(env.reset()).float())
        player.action_train()
        self.assertTrue(all(not values for values in player.option_values.values()))
        reward = player.rewards[0]
        # R1 and playing_value coincide, so both retained R2 formulas agree here.
        targets = ((player.values, reward), (player.values_intrinsic, 0.),
                   (player.values2, (1. - self.args.gamma) * reward),
                   (player.values_intrinsic2, 0.))
        for values, target in targets:
            values[0] = torch.tensor([[target]], requires_grad=True)
            values.append(torch.zeros(1, 1))
        losses = compute_losses(self.args, player, torch.zeros(1, 1), None, None)
        self.assertEqual(losses[2].item(), 0.)
        self.assertEqual(losses[3].item(), 0.)

    def test_l2_target_uses_detached_l1_value_instead_of_return(self):
        env = FakeGame(life_length=1)
        player = Agent(self.net, env, self.args, torch.from_numpy(env.reset()).float())
        player.action_train()
        player.rewards[0] = 1.
        l1_value = torch.tensor([[8.]], requires_grad=True)
        l2_value = torch.tensor([[.25]], requires_grad=True)
        player.values[0] = l1_value
        player.values2[0] = l2_value
        self.assertTrue(all(not values for values in player.option_values.values()))
        for values in (player.values, player.values2, player.values_intrinsic, player.values_intrinsic2):
            values.append(torch.zeros(1, 1))
        losses = compute_losses(self.args, player, torch.zeros(1, 1), None, None)
        l1_loss = .5 * (1. - l1_value).pow(2)
        l2_loss = losses[2] - l1_loss
        expected_target = (1. - self.args.gamma) * 8.
        self.assertAlmostEqual(l2_loss.item(), .5 * (expected_target - .25) ** 2)
        old_return_target = (1. - self.args.gamma) * 1.
        self.assertNotAlmostEqual(l2_loss.item(), .5 * (old_return_target - .25) ** 2)
        l1_grad, l2_grad = torch.autograd.grad(l2_loss.sum(), (l1_value, l2_value))
        self.assertTrue(torch.equal(l1_grad, torch.zeros_like(l1_value)))
        self.assertAlmostEqual(l2_grad.item(), .25 - expected_target)

    def test_existing_checkpoint_schemas_round_trip(self):
        x = frame()
        for cls, l2_width in ((model.A3CRules2378OracleTwoLevel, 1),
                              (model.A3CRules2378OracleTwoLevelNonCompositeCritics, 2)):
            with self.subTest(model=cls.__name__):
                original = cls(1, SimpleNamespace(n=NUM_ACTIONS), self.args)
                restored = cls(1, SimpleNamespace(n=NUM_ACTIONS), self.args)
                restored.load_state_dict(original.state_dict(), strict=True)
                self.assertEqual(restored.critic_linear2.out_features, l2_width)
                a = original(x, None, None, option_index=1)
                b = restored(x, None, None, option_index=1)
                for key in ('value', 'value_intrinsic', 'value2', 'value_intrinsic2'):
                    self.assertTrue(torch.equal(a[key], b[key]))
                self.assertEqual('option_value2' in b, l2_width == 2)
        with self.assertRaises(RuntimeError):
            self.net.load_state_dict(original.state_dict(), strict=True)

    def test_new_config_preserves_dec19_settings_except_environment_and_model(self):
        root = Path(__file__).resolve().parents[1] / 'configs'
        baseline, current = configparser.ConfigParser(), configparser.ConfigParser()
        baseline.read(root / 'run_config_oracle_two_level_noncomposite_full_20261219.ini')
        current.read(root / 'run_config_oracle_two_level_noncomposite_l1_20261222.ini')
        before, after = dict(baseline['DEFAULT']), dict(current['DEFAULT'])
        self.assertEqual(after.pop('model_type'), type(self.net).__name__)
        self.assertEqual(after.pop('experiment_name'), 'oracle_two_level_noncomposite_l1_20261222')
        self.assertEqual(after.pop('env'), 'PongDeterministic-v4')
        before.pop('model_type')
        before.pop('experiment_name')
        self.assertEqual(before.pop('env'), 'PongNoFrameskip-v4')
        self.assertEqual(before, after)
        self.assertEqual(current['DEFAULT'].getint('skip_rate'), 4)
        before_slurm, after_slurm = dict(baseline['slurm']), dict(current['slurm'])
        for key in baseline.defaults():
            before_slurm.pop(key)
        for key in current.defaults():
            after_slurm.pop(key)
        self.assertEqual(before_slurm, after_slurm)
        config_path = root / 'run_config_oracle_two_level_noncomposite_l1_20261222.ini'
        with patch.object(sys, 'argv', ['main.py', str(config_path)]):
            training = runpy.run_path(str(root.parent / 'src/main.py'))['args']
        with patch.object(sys, 'argv', ['eval.py', '--config', str(config_path),
                                        '--model-path', 'unused.dat']):
            evaluation = eval_module.parse_args()
        for args in (training, evaluation):
            self.assertEqual(args.env, 'PongDeterministic-v4')
            self.assertEqual(args.skip_rate, 4)
            self.assertEqual(args.num_options, 2)
            self.assertEqual(args.model_type, type(self.net).__name__)


class DirectOneLevelTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.config = root / 'configs/run_config_one_level_pong_deterministic_20261222.ini'
        with patch.object(sys, 'argv', ['main.py', str(self.config)]):
            self.args = runpy.run_path(str(root / 'src/main.py'))['args']
        torch.manual_seed(self.args.seed)
        self.net = model.A3CRules2378NoOracleNoSplitSharedDiff(
            1, SimpleNamespace(n=NUM_ACTIONS), self.args,
        )

    def test_cli_config_and_direct_heads(self):
        with patch.object(sys, 'argv', ['eval.py', '--config', str(self.config),
                                        '--model-path', 'unused.dat']):
            evaluation = eval_module.parse_args()
        for args in (self.args, evaluation):
            self.assertEqual(args.model_type, 'A3CRules2378NoOracleNoSplitSharedDiff')
            self.assertEqual(args.env, 'PongDeterministic-v4')
            self.assertEqual(args.skip_rate, 4)
            self.assertFalse(hasattr(args, 'num_options'))
        self.assertEqual(self.args.gamma, .875)
        self.assertEqual(self.args.gamma_memory, 0.)
        self.assertEqual(self.args.w_restoration_loss, 0.)
        self.assertEqual(self.args.delta_t_mode, 'advantage')
        self.assertEqual(self.args.workers, 32)
        self.assertEqual(self.args.total_steps_stop, 15000000)
        output = self.net(frame(), None, None)
        self.assertEqual(output['action_logits'].shape, (1, NUM_ACTIONS))
        self.assertEqual(output['value'].shape, (1, 1))
        self.assertIsNone(output['value_intrinsic'])
        self.assertIsNone(output['oracle1_prediction'])
        self.assertIsNone(self.net.decoder)
        self.assertNotIn('option_logits', output)

    def test_evaluation_records_only_available_heads_and_targets(self):
        args = SimpleNamespace(num_episodes=1, max_episode_length=4,
                               render=False, render_freq=1, model_path='direct.dat',
                               on_cluster=False)
        for cls, features, intrinsic, two_level in (
                (models.A3CRules2378NoOracleNoSplitSharedDiff, False, False, False),
                (models.A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic, True, True, False),
                (models.A3CRules2378OracleTwoLevel, True, True, True),
                (models.A3CRules2378OracleTwoLevelNonCompositeCriticsL1, True, True, True)):
            with self.subTest(model=cls.__name__):
                construction_args = SimpleNamespace(**vars(self.args))
                construction_args.num_options = 2
                net = cls(1, SimpleNamespace(n=NUM_ACTIONS), construction_args)
                net.eval()
                episodes = eval_module.run_evaluation(net, FakeGame(life_length=3), args)
                record = episodes[0]
                self.assertEqual(record['Vs'].shape, (3, 1))
                self.assertEqual(record['Q11s'].shape, (3, NUM_ACTIONS))
                self.assertEqual('ss' in record, features)
                self.assertEqual('Vs_intrinsic' in record, intrinsic)
                self.assertEqual('oos' in record, two_level)
                all_options = cls is models.A3CRules2378OracleTwoLevelNonCompositeCriticsL1
                self.assertEqual('Vs_options' in record, all_options)
                if all_options:
                    for selected, vector in (('Vs', 'Vs_options'), ('Vs_intrinsic', 'Vs_intrinsic_options')):
                        self.assertEqual(record[vector].shape, (3, 2))
                        self.assertTrue(np.array_equal(record[selected],
                            np.take_along_axis(record[vector], record['oos'], axis=1)))
                with tempfile.TemporaryDirectory() as folder:
                    args.output_dir = folder
                    eval_module.save_eval_results(episodes, args)
                    names = {path.name for path in Path(folder).glob('*.npy')}
                    self.assertEqual('direct_Vs_intrinsic.npy' in names, intrinsic)
                    self.assertEqual('direct_ss.npy' in names, features)
                    self.assertEqual('direct_oos.npy' in names, two_level)

    def test_direct_a3c_training_updates_actor_and_external_critic(self):
        with tempfile.TemporaryDirectory() as folder:
            self.args.log_dir = folder + '/'
            self.args.total_steps_stop = 60
            self.args.num_steps = 8
            self.args.monitor_s = False
            before = {name: parameter.detach().clone()
                      for name, parameter in self.net.named_parameters()}
            optimizer = SharedAdam(self.net.parameters(), lr=self.args.lr)
            frames_total = SimpleNamespace(value=0)
            with patch.object(trainer_base, 'atari_env', side_effect=lambda *inputs: FakeGame(life_length=20)):
                train_module.train(0, self.args, self.net, optimizer, {}, frames_total)
            self.assertGreater(frames_total.value, 60)
            for name in ('actor_linear.weight', 'critic_linear.weight'):
                parameter = dict(self.net.named_parameters())[name]
                self.assertFalse(torch.equal(parameter, before[name]))
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertFalse(any('intrinsic' in name for name in before))


class OptionReturnsTest(unittest.TestCase):
    def test_hand_example(self):
        # Steps (forward in time): option 0, 0, 1. Rewards 1, 0, 2. gamma 0.5.
        # Option 0 ended after step 1 with value 10. Batch tail value is 4.
        gamma = 0.5
        returns = [None, None]
        active = [False, False]
        r_step2 = option_activation_returns(active, returns, 1, 2.0, gamma, torch.tensor(4.0))
        self.assertAlmostEqual(r_step2.item(), 0.5 * 4 + 2)
        r_step1 = option_activation_returns(active, returns, 0, 0.0, gamma, torch.tensor(10.0))
        self.assertAlmostEqual(r_step1.item(), 0.5 * 10 + 0)
        self.assertAlmostEqual(returns[1].item(), 0.5 * (0.5 * 4 + 2))
        r_step0 = option_activation_returns(active, returns, 0, 1.0, gamma, None)
        self.assertAlmostEqual(r_step0.item(), 0.5 * 5 + 1)


class AgentTest(unittest.TestCase):
    def test_memory_and_storage(self):
        torch.manual_seed(0)
        args = make_args(num_options=2)
        env = FakeGame(life_length=5)
        player = Agent(None, env, args, None)
        player.model = model.A3CRules2378OracleTwoLevel(1, env.action_space, args)
        player.state = torch.from_numpy(env.reset()).float()

        player.action_train()
        self.assertIsNotNone(player.memory_state['memdiff_sum'])
        self.assertEqual(player.memory_state['memdiff_count'], 1)
        self.assertIsNotNone(player.memory_state['memdiff2_sum'])
        self.assertEqual(player.memory_state['memdiff2_count'], 1)
        self.assertEqual(player.memory_state['memdiff2_sum'].shape, (1, 32, 4, 4))
        resets = []
        original_reset = player.reset_memory

        def reset():
            resets.append((player.memory_state['memdiff_count'],
                           player.memory_state['memdiff2_count']))
            original_reset()

        with patch.object(player, 'reset_memory', side_effect=reset):
            for _ in range(4):
                player.action_train()
        self.assertTrue(player.done)
        self.assertEqual(resets, [(5, 5)])
        self.assertEqual(player.memory_state, {})
        player.reset_memory()
        self.assertEqual(player.memory_state, {})

        n = len(player.rewards)
        self.assertEqual(n, 5)
        for name in ['log_probs', 'values', 'values_intrinsic', 'x_restoreds',
                     'actions2', 'log_probs2', 'values2', 'values_intrinsic2',
                     'oracle2_preds', 'option_end_values']:
            self.assertEqual(len(getattr(player, name)), n, name)
        # one extra (zero) state after the lost life
        self.assertEqual(len(player.s1_states), n + 1)
        self.assertTrue(torch.all(player.s1_states[-1] == 0))
        self.assertEqual(len(player.s2_states), n + 1)
        self.assertTrue(torch.all(player.s2_states[-1] == 0))
        # option-end values are filled exactly where the option changes
        for i in range(n - 1):
            changed = player.actions2[i].item() != player.actions2[i + 1].item()
            self.assertEqual(player.option_end_values[i] is not None, changed)
        self.assertIsNone(player.option_end_values[-1])


class TrainLoopTest(unittest.TestCase):
    def test_a_few_batches(self):
        self._check_a_few_batches('A3CRules2378OracleTwoLevel')

    def test_non_composite_critics_a_few_batches(self):
        self._check_a_few_batches('A3CRules2378OracleTwoLevelNonCompositeCritics')

    def test_non_composite_l1_critics_a_few_batches(self):
        self._check_a_few_batches('A3CRules2378OracleTwoLevelNonCompositeCriticsL1')

    def _check_a_few_batches(self, model_type):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(log_dir=tmp + "/", num_steps=8, total_steps_stop=60,
                             model_type=model_type)
            env = FakeGame(life_length=20)
            shared_model = getattr(model, model_type)(1, env.action_space, args)
            before = {name: parameter.detach().clone()
                      for name, parameter in shared_model.named_parameters()}
            optimizer = SharedAdam(shared_model.parameters(), lr=args.lr)
            frames_total = SimpleNamespace(value=0)

            boundaries = []
            original_detach = Agent.detach_memory

            def detach(player):
                counts = (player.memory_state.get('memdiff_count', 0),
                          player.memory_state.get('memdiff2_count', 0))
                original_detach(player)
                self.assertEqual((player.memory_state.get('memdiff_count', 0),
                                  player.memory_state.get('memdiff2_count', 0)), counts)
                for value in player.memory_state.values():
                    if torch.is_tensor(value):
                        self.assertIsNone(value.grad_fn)
                boundaries.append(counts)

            with patch.object(trainer_base, 'atari_env', side_effect=lambda *inputs: FakeGame(life_length=20)), \
                    patch.object(Agent, 'detach_memory', detach):
                train_module.train(0, args, shared_model, optimizer, {}, frames_total)

            self.assertGreater(frames_total.value, 60)
            self.assertEqual(boundaries[:2], [(8, 8), (16, 16)])
            self.assertIn((0, 0), boundaries)
            self.assertFalse(args.use_rmsnorm)
            self.assertIn('shared_encoder.rmsnorm.scale', before)
            for name, parameter in shared_model.named_parameters():
                if name == 'shared_encoder.rmsnorm.scale':
                    self.assertTrue(torch.equal(before[name], parameter), name)
                    self.assertIsNone(parameter.grad, name)
                else:
                    self.assertFalse(torch.equal(before[name], parameter), name)
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)

            log_dir = os.path.join(tmp, args.experiment_name)
            with open(os.path.join(log_dir, "losses_rank0.csv")) as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ['batch_num', 'policy_loss', 'value_loss',
                                       'kld_loss', 'restoration_loss', 'value_intrinsic_loss'])
            self.assertGreater(len(rows), 5)
            for row in rows[1:]:
                self.assertTrue(all(np.isfinite(float(v)) for v in row))
            self.assertTrue(os.path.exists(
                os.path.join(log_dir, "s_monitor_FakeGame_rank0_game1.pkl")))


if __name__ == "__main__":
    unittest.main()
