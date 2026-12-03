import copy
from contextlib import ExitStack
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
from trainer import base as trainer_base


class _Environment:
    observation_space = SimpleNamespace(shape=(4, 80, 80))
    action_space = SimpleNamespace(n=3)

    def seed(self, seed):
        self.random = np.random.RandomState(seed)

    def reset(self):
        return self.random.standard_normal(self.observation_space.shape).astype(np.float32)

    def step(self, action):
        return self.reset(), 1.0, False, {}


def _legacy_tuple_view(model_type):
    """Expose the current model through the legacy trainer's tuple protocol."""
    defaults = {
        'prev_shared': None, 'memdiff_sum': None, 'memdiff_count': 0,
        'memdiff_w': 0.0, 'memdiff_w_prev': 1.0,
    }

    class TupleView(model_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._tuple_memory_state = {}

        def forward(self, inputs, hx, cx, mem=None):
            output = super().forward(inputs, hx, cx, memory_state=self._tuple_memory_state)
            self._tuple_memory_state = output['memory_state']
            values = [output[key] for key in ('value', 'action_logits', 'hx', 'cx', 'oracle1_prediction')]
            if output['value_intrinsic'] is not None:
                values.append(output['value_intrinsic'])
            if 'shared_state' in output:
                values.append(output['shared_state'])
            return tuple(values)

    for name, default in defaults.items():
        def read(self, name=name, default=default):
            return self._tuple_memory_state.get(name, default)

        def write(self, value, name=name):
            self._tuple_memory_state = {**self._tuple_memory_state, name: value}

        setattr(TupleView, name, property(read, write))
    return TupleView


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
        from trainer import one_level as train_one_level
        from trainer import legacy as train_legacy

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
                    (train_legacy, train._train_legacy_hierarchy, reference),
                    (train_one_level, train_one_level.train, extracted),
                ):
                    optimizer = torch.optim.SGD(shared.parameters(), lr=args.lr)
                    counter = SimpleNamespace(value=0)
                    with patch.object(trainer_base, 'atari_env', return_value=_Environment()):
                        if owner is train_legacy:
                            view = _legacy_tuple_view(getattr(model, args.model_type))
                            with patch.object(model, args.model_type, view):
                                trainer(0, args, shared, optimizer, {}, counter)
                        else:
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
        from trainer import one_level as train_one_level
        from loss import one_level as one_level_loss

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
                with patch.object(trainer_base, 'atari_env', return_value=TerminalEnvironment()):
                    with patch.object(one_level_loss, 'compute_oracle_losses', wraps=one_level_loss.compute_oracle_losses) as loss:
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

    def test_legacy_terminal_and_tail_rollouts_match_one_level(self):
        from trainer import legacy as train_legacy
        from trainer import one_level as train_one_level
        from loss import legacy as legacy_loss
        from loss import one_level as one_level_loss

        class ThreeStepEnvironment(_Environment):
            def __init__(self, terminal):
                self.terminal = terminal
                self.steps = 0

            def step(self, action):
                self.steps += 1
                return (self.reset(), (1.0, -1.0, 0.5)[self.steps - 1],
                        self.terminal and self.steps == 3, {})

        def snapshot(value):
            if torch.is_tensor(value):
                return value.detach().clone()
            if isinstance(value, (tuple, list)):
                return type(value)(snapshot(item) for item in value)
            return value

        def freeze(network, frozen):
            if frozen:
                for module in (network.shared_encoder, network.critic_linear_intrinsic):
                    for parameter in module.parameters():
                        parameter.requires_grad_(False)

        cases = (
            ('Full', 'oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0_restoration_0_20261031', 1.0, False),
            ('NoInternal', 'oracle_nosplit_concat_memdiff_both_no_oracle_8_64_v2', 0.0, False),
            ('Directmemdiff', 'direct_critic_memdiff_both_32workers_gamma_0p9375_memory_0_20261116', 0.0, False),
            ('FrozenFull', 'oracle_shared_future_intrinsic_memdiff_both_32workers_gamma_0p9375_memory_0_restoration_0_20261031', 1.0, True),
        )
        for label, token, intrinsic_weight, frozen in cases:
            for terminal in (False, True):
                with self.subTest(model=label, terminal=terminal):
                    args = self._args(token)
                    args.seed = 17
                    args.gpu_ids = [-1]
                    args.distributed_step_size = []
                    args.save_model_steps = 0
                    model_type = getattr(model, args.model_type)
                    torch.manual_seed(17)
                    reference = model_type(4, _Environment.action_space, args)
                    extracted = model_type(4, _Environment.action_space, args)
                    extracted.load_state_dict(reference.state_dict())
                    initial = {name: value.clone() for name, value in reference.state_dict().items()}
                    results = []
                    for owner, loss_owner, trainer, shared in (
                        (train_legacy, legacy_loss, train_legacy.train, reference),
                        (train_one_level, one_level_loss, train_one_level.train, extracted),
                    ):
                        freeze(shared, frozen)
                        trainer_type = owner.LegacyTrainer if owner is train_legacy else owner.OneLevelTrainer
                        base_agent = trainer_type.agent_class

                        class FreezeAgent(base_agent):
                            def action_train(self):
                                freeze(self.model, frozen)
                                return super().action_train()

                        recorded = {'losses': [], 'totals': [], 'weights': []}
                        compute_oracle_losses = loss_owner.compute_oracle_losses
                        compute_losses = owner.compute_losses

                        def record_oracle(*inputs, **kwargs):
                            output = compute_oracle_losses(*inputs, **kwargs)
                            recorded['losses'].append(snapshot(output))
                            recorded['weights'].append(inputs[-1])
                            return output

                        def record_total(*inputs, **kwargs):
                            output = compute_losses(*inputs, **kwargs)
                            recorded['totals'].append(snapshot(output[0]))
                            return output

                        optimizer = torch.optim.SGD(shared.parameters(), lr=args.lr)
                        counter = SimpleNamespace(value=0)
                        with ExitStack() as stack:
                            stack.enter_context(patch.object(trainer_base, 'atari_env', return_value=ThreeStepEnvironment(terminal)))
                            stack.enter_context(patch.object(trainer_type, 'agent_class', FreezeAgent))
                            stack.enter_context(patch.object(loss_owner, 'compute_oracle_losses', side_effect=record_oracle))
                            stack.enter_context(patch.object(owner, 'compute_losses', side_effect=record_total))
                            if owner is train_legacy:
                                stack.enter_context(patch.object(model, args.model_type, _legacy_tuple_view(model_type)))
                            trainer(0, args, shared, optimizer, {}, counter)
                        self.assertEqual(counter.value, 3)
                        self.assertEqual(recorded['weights'], [intrinsic_weight])
                        self.assertEqual(len(recorded['losses']), 1)
                        self.assertEqual(len(recorded['totals']), 1)
                        self.assertTrue(torch.isfinite(recorded['totals'][0]).all().item())
                        self.assertTrue(any(not torch.equal(initial[name], value)
                                            for name, value in shared.state_dict().items()))
                        results.append(recorded)

                    for expected, actual in zip(results[0]['losses'][0], results[1]['losses'][0]):
                        if torch.is_tensor(expected):
                            self.assertTrue(torch.equal(actual, expected))
                        else:
                            self.assertEqual(actual, expected)
                    self.assertTrue(torch.equal(results[0]['totals'][0], results[1]['totals'][0]))
                    for name, expected in reference.state_dict().items():
                        self.assertTrue(torch.equal(extracted.state_dict()[name], expected), name)
                    actual_parameters = dict(extracted.named_parameters())
                    for name, expected in reference.named_parameters():
                        actual = actual_parameters[name]
                        if expected.grad is None:
                            self.assertIsNone(actual.grad, name)
                        else:
                            self.assertTrue(torch.isfinite(actual.grad).all().item(), name)
                            self.assertTrue(torch.equal(actual.grad, expected.grad), name)
                    for name in ('actor_linear', 'critic_linear'):
                        self.assertGreater(float(getattr(extracted, name).weight.grad.abs().sum()), 0.0)
                    if intrinsic_weight:
                        self.assertGreater(float(extracted.shared_future_delta_head.weight.grad.abs().sum()), 0.0)
                        if frozen:
                            self.assertTrue(all(parameter.grad is None
                                                for parameter in extracted.shared_encoder.parameters()))
                            self.assertTrue(all(parameter.grad is None
                                                for parameter in extracted.critic_linear_intrinsic.parameters()))
                        else:
                            self.assertGreater(float(extracted.critic_linear_intrinsic.weight.grad.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
