import copy
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import model
import train


class _Environment:
    observation_space = SimpleNamespace(shape=(4, 80, 80))
    action_space = SimpleNamespace(n=3)

    def seed(self, seed):
        self.random = np.random.RandomState(seed)

    def reset(self):
        return self.random.standard_normal(self.observation_space.shape).astype(np.float32)

    def step(self, action):
        return self.reset(), 1.0, False, {}


class TrainOneLevelTest(unittest.TestCase):
    def _args(self, token):
        config_path = ROOT / 'configs' / f'run_config_{token}.ini'
        with patch.object(sys, 'argv', ['main.py', str(config_path), '1']):
            args = runpy.run_path(str(ROOT / 'src/main.py'), run_name='one_level_preflight')['args']
        args = copy.deepcopy(args)
        args.num_steps = 3
        args.total_steps_stop = 0
        args.monitor_s = args.monitor_losses = args.monitor_cosine_const = False
        return args

    def test_configured_training_preserves_gradients_and_parameter_updates(self):
        import train_one_level

        for token in (
            'oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0_restoration_0_20261031',
            'direct_critic_memdiff_both_32workers_gamma_0p9375_memory_0_20261116',
            'direct_critic_shared_32workers_gamma_0p9375_20261116',
        ):
            with self.subTest(config=token):
                args = self._args(token)
                reference = getattr(model, args.model_type)(4, _Environment.action_space, args)
                extracted = getattr(model, args.model_type)(4, _Environment.action_space, args)
                extracted.load_state_dict(reference.state_dict())
                for owner, trainer, shared in (
                    (train, train._train_legacy_hierarchy, reference),
                    (train_one_level, train_one_level.train, extracted),
                ):
                    optimizer = torch.optim.SGD(shared.parameters(), lr=args.lr)
                    counter = SimpleNamespace(value=0)
                    with patch.object(owner, 'atari_env', return_value=_Environment()):
                        trainer(0, args, shared, optimizer, {}, counter)
                    self.assertEqual(counter.value, 3)

                actual_parameters = dict(extracted.named_parameters())
                for name, expected in reference.named_parameters():
                    actual = actual_parameters[name]
                    self.assertTrue(torch.equal(actual, expected), name)
                    if expected.grad is None:
                        self.assertIsNone(actual.grad, name)
                    else:
                        self.assertTrue(torch.isfinite(actual.grad).all().item(), name)
                        self.assertTrue(torch.equal(actual.grad, expected.grad), name)
                for name in ('actor_linear', 'critic_linear'):
                    self.assertGreater(float(getattr(extracted, name).weight.grad.abs().sum()), 0.0)
                if token.startswith('oracle_'):
                    for name in ('critic_linear_intrinsic', 'shared_future_delta_head'):
                        self.assertGreater(float(getattr(extracted, name).weight.grad.abs().sum()), 0.0)

    def test_first_terminal_rollout_uses_the_correct_intrinsic_critic_weight(self):
        import train_one_level

        class TerminalEnvironment(_Environment):
            def step(self, action):
                return self.reset(), 1.0, True, {}

        for token, intrinsic_weight in (
            ('oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0_restoration_0_20261031', 1.0),
            ('oracle_nosplit_concat_memdiff_both_no_oracle_8_64_v2', 0.0),
            ('direct_critic_shared_32workers_gamma_0p9375_20261116', 0.0),
        ):
            with self.subTest(config=token):
                args = self._args(token)
                shared = getattr(model, args.model_type)(4, _Environment.action_space, args)
                optimizer = torch.optim.SGD(shared.parameters(), lr=args.lr)
                counter = SimpleNamespace(value=0)
                with patch.object(train_one_level, 'atari_env', return_value=TerminalEnvironment()):
                    with patch.object(train_one_level, 'compute_oracle_losses', wraps=train_one_level.compute_oracle_losses) as loss:
                        train_one_level.train(0, args, shared, optimizer, {}, counter)
                self.assertEqual(counter.value, 1)
                self.assertEqual(loss.call_args[0][-1], intrinsic_weight)
                for name in ('actor_linear', 'critic_linear'):
                    gradient = getattr(shared, name).weight.grad
                    self.assertTrue(torch.isfinite(gradient).all().item())
                    self.assertGreater(float(gradient.abs().sum()), 0.0)
                if intrinsic_weight:
                    for name in ('critic_linear_intrinsic', 'shared_future_delta_head'):
                        gradient = getattr(shared, name).weight.grad
                        self.assertTrue(torch.isfinite(gradient).all().item())
                        self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
