"""Checks for the two-level oracle model with memory.

Run from the repository root:
    python -m unittest discover tests
"""
import csv
import os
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
import train as train_module
from trainer import base as trainer_base
from loss.two_level import option_activation_returns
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

    def test_each_option_has_its_own_level1_critic_heads(self):
        self.assertEqual(len(self.net.critic_linears), 3)
        self.assertEqual(len(self.net.critic_linears_intrinsic), 3)
        self.assertFalse(hasattr(self.net, 'critic_linear'))
        self.assertFalse(hasattr(self.net, 'critic_linear_intrinsic'))
        critic_dim = self.net._critic_branch_channels() * 16
        actor_dim = self.net._actor_branch_channels() * 16
        for head in self.net.critic_linears:
            self.assertEqual(head.in_features, critic_dim)
            self.assertEqual(head.out_features, 1)
        for head in self.net.critic_linears_intrinsic:
            self.assertEqual(head.in_features, actor_dim)
            self.assertEqual(head.out_features, 1)

    def test_selected_option_uses_only_its_critic_heads(self):
        x = frame()
        with torch.no_grad():
            for index, head in enumerate(self.net.critic_linears):
                head.weight.zero_()
                head.bias.fill_(float(index + 1))
            for index, head in enumerate(self.net.critic_linears_intrinsic):
                head.weight.zero_()
                head.bias.fill_(float(10 + index))
        first = self.net(x, None, None, option_index=0)
        second = self.net(x, None, None, option_index=2)
        self.assertAlmostEqual(first['value'].item(), 1.0)
        self.assertAlmostEqual(second['value'].item(), 3.0)
        self.assertAlmostEqual(first['value_intrinsic'].item(), 10.0)
        self.assertAlmostEqual(second['value_intrinsic'].item(), 12.0)

    def test_backward_reaches_only_the_played_option_heads(self):
        out = self.net(frame(), None, None, option_index=1)
        (out['value'].sum() + out['value_intrinsic'].sum()).backward()
        for index in range(3):
            external_grad = self.net.critic_linears[index].weight.grad
            intrinsic_grad = self.net.critic_linears_intrinsic[index].weight.grad
            if index == 1:
                self.assertIsNotNone(external_grad)
                self.assertIsNotNone(intrinsic_grad)
            else:
                self.assertIsNone(external_grad)
                self.assertIsNone(intrinsic_grad)

    def test_old_shared_critic_checkpoint_is_rejected(self):
        state = self.net.state_dict()
        for name in list(state):
            if name.startswith('critic_linears.') or name.startswith(
                    'critic_linears_intrinsic.'):
                del state[name]
        state['critic_linear.weight'] = torch.zeros(1, 4)
        state['critic_linear.bias'] = torch.zeros(1)
        state['critic_linear_intrinsic.weight'] = torch.zeros(1, 4)
        state['critic_linear_intrinsic.bias'] = torch.zeros(1)
        with self.assertRaises(RuntimeError):
            self.net.load_state_dict(state)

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
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            args = make_args(log_dir=tmp + "/", num_steps=8, total_steps_stop=60)
            env = FakeGame(life_length=20)
            shared_model = model.A3CRules2378OracleTwoLevel(1, env.action_space, args)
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
            played_heads = 0
            for name, parameter in shared_model.named_parameters():
                if name == 'shared_encoder.rmsnorm.scale':
                    self.assertTrue(torch.equal(before[name], parameter), name)
                    self.assertIsNone(parameter.grad, name)
                elif name.startswith('critic_linears.') or name.startswith(
                        'critic_linears_intrinsic.'):
                    if parameter.grad is None:
                        self.assertTrue(torch.equal(before[name], parameter), name)
                    else:
                        played_heads += 1
                        self.assertFalse(torch.equal(before[name], parameter), name)
                        self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
                else:
                    self.assertFalse(torch.equal(before[name], parameter), name)
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
            self.assertGreater(played_heads, 0)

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
