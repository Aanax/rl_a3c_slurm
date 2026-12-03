import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import model
import model.one_level as one_level_model
from loss.one_level import compute_oracle_losses
from agent import OneLevelAgent as Agent
from test_bootstrap_temporal_state import _bootstrap_block


def _args(memory=True):
    return SimpleNamespace(
        hidden_size=1024, use_rmsnorm=False, monitor_s=False,
        actor_input_mode='concat_memdiff' if memory else 'shared',
        critic_input_mode='concat_memdiff' if memory else 'shared',
        gamma_memory=0.0, gamma=0.9375, gamma_oracle=0.0,
        tau=1.0, w_restoration_loss=0.0, relu_g_const=False,
        delta_t_mode='advantage', empirical_distribution_correction=False,
        empirical_distribution_correction_epsilon=0.0, entropy_coef=0.0,
    )


def _new_model(memory):
    name = ('A3CRules2378NoOracleNoSplitSharedDiff' if memory
            else 'A3CRules2378NoOracleNoSplitShared')
    assert hasattr(model, name), 'missing direct-critic ablation class: ' + name
    return getattr(model, name)(4, SimpleNamespace(n=3), _args(memory))


class _Env:
    def step(self, action):
        assert 0 <= action < 3
        return np.ones((4, 80, 80), dtype=np.float32), 1.0, False, {}


class DirectCriticAblationsTest(unittest.TestCase):
    def test_heads_are_absent_and_forward_keeps_optional_oracle_contract(self):
        for memory in (False, True):
            with self.subTest(memory=memory):
                # Constructing an oracle and deleting it would also fail this check.
                with patch.object(one_level_model, 'DecoderRules234', side_effect=AssertionError('oracle constructed')):
                    network = _new_model(memory)
                self.assertIsInstance(network, model.A3CRules2378OracleNoSplitEncoders)
                self.assertEqual(isinstance(network, model._SharedFeatureDiffMixin), memory)
                self.assertNotIsInstance(network, model._IntrinsicCriticMixin)
                self.assertNotIsInstance(network, model._FutureSharedDiffTargetMixin)
                for name, _ in list(network.named_modules()) + list(network.named_parameters()):
                    self.assertFalse(any(part in name for part in
                                         ('decoder', 'intrinsic', 'future_delta')))
                width = 2048 if memory else 1024
                self.assertEqual(network.actor_linear.in_features, width)
                self.assertEqual(network.critic_linear.in_features, width)
                output = network(torch.randn(1, 4, 80, 80), None, None)
                self.assertEqual(set(output), {'value', 'action_logits', 'hx', 'cx',
                                              'oracle1_prediction', 'value_intrinsic',
                                              'kl', 'memory_state'})
                self.assertIsNone(output['oracle1_prediction'])
                self.assertIsNone(output['value_intrinsic'])
                self.assertEqual(tuple(output['value'].shape), (1, 1))
                self.assertEqual(tuple(output['action_logits'].shape), (1, 3))
                self.assertTrue(all(torch.isfinite(output[name]).all().item()
                                    for name in ('value', 'action_logits', 'hx', 'cx')))
                if not memory:
                    self.assertFalse(hasattr(network, 'prev_shared'))
                    self.assertFalse(hasattr(network, 'memdiff_sum'))

    def test_gamma_zero_memory_is_previous_shared_delta_for_both_heads(self):
        network = _new_model(True)
        actor_inputs, critic_inputs, shared_outputs = [], [], []
        hooks = [
            network.actor_linear.register_forward_pre_hook(
                lambda module, inputs: actor_inputs.append(inputs[0])),
            network.critic_linear.register_forward_pre_hook(
                lambda module, inputs: critic_inputs.append(inputs[0])),
            network.shared_encoder.register_forward_hook(
                lambda module, inputs, output: shared_outputs.append(output[0].reshape(1, -1))),
        ]
        try:
            state = network(torch.zeros(1, 4, 80, 80), None, None)['memory_state']
            self.assertEqual((state['memdiff_count'], state['memdiff_w'], state['memdiff_w_prev']),
                             (1, 1.0, 1.0))
            state = network(torch.ones(1, 4, 80, 80), None, None, state)['memory_state']
            self.assertEqual((state['memdiff_count'], state['memdiff_w'], state['memdiff_w_prev']),
                             (2, 1.0, 1.0))
        finally:
            for hook in hooks:
                hook.remove()
        for inputs in (actor_inputs, critic_inputs):
            self.assertTrue(torch.equal(inputs[0][:, :1024], shared_outputs[0]))
            self.assertTrue(torch.equal(inputs[0][:, 1024:], torch.zeros_like(shared_outputs[0])))
            self.assertTrue(torch.equal(inputs[1][:, :1024], shared_outputs[1]))
            self.assertTrue(torch.allclose(inputs[1][:, 1024:], shared_outputs[1] - shared_outputs[0]))
        self.assertIsNotNone(state['memdiff_sum'].grad_fn)
        self.assertIsNotNone(state['prev_shared'].grad_fn)

    def test_agent_and_external_only_policy_and_value_gradients(self):
        for memory in (False, True):
            with self.subTest(memory=memory):
                network = _new_model(memory)
                args = _args(memory)
                agent = Agent(network, _Env(), args, torch.ones(4, 80, 80))
                agent.action_train()
                self.assertEqual(agent.x_restoreds, [])
                self.assertEqual(agent.shared_states, [])
                self.assertFalse(agent.values_intrinsic[0].requires_grad)
                value = agent.values[0]
                log_prob = agent.log_probs[0]
                value.retain_grad()
                log_prob.retain_grad()
                bootstrap = torch.tensor([[0.5]])
                agent.values.append(bootstrap)
                agent.values_intrinsic.append(bootstrap)
                intrinsic_bootstrap = torch.tensor([[99.0]], requires_grad=True)
                policy, critic, intrinsic, restoration, cosines = compute_oracle_losses(
                    args, agent, bootstrap, intrinsic_bootstrap, 1.0)
                # Reward=1, bootstrap=.5: R=1+.9375*.5=1.46875.
                advantage = 1.46875 - value.detach()
                self.assertTrue(torch.allclose(policy, -log_prob * advantage))
                self.assertEqual((intrinsic, restoration, cosines), (0, 0, []))
                policy.backward(retain_graph=True)
                self.assertTrue(torch.allclose(log_prob.grad, -advantage))
                self.assertIsNone(value.grad)
                self.assertIsNone(intrinsic_bootstrap.grad)
                network.zero_grad()
                critic.backward()
                self.assertTrue(torch.allclose(value.grad, -advantage))
                self.assertGreater(network.critic_linear.weight.grad.abs().sum().item(), 0.0)
                agent.action_test()
                self.assertEqual(agent.eps_len, 2)

    def test_actual_training_bootstrap_and_rollout_detach(self):
        train_path = Path(__file__).resolve().parents[1] / 'src' / 'trainer' / 'base.py'
        tree = ast.parse(train_path.read_text())
        detach_calls = [node for node in ast.walk(tree) if isinstance(node, ast.Expr)
                        and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute)
                        and node.value.func.attr == 'detach_memory']
        self.assertEqual(len(detach_calls), 1)
        detach_code = compile(ast.Module(body=detach_calls, type_ignores=[]), str(train_path), 'exec')
        for memory in (False, True):
            with self.subTest(memory=memory):
                network = _new_model(memory)
                reference = _new_model(memory)
                reference.load_state_dict(network.state_dict())
                player = Agent(network, _Env(), _args(memory), torch.ones(4, 80, 80))
                reference_state = {}
                for state in (torch.zeros(1, 4, 80, 80), torch.ones(1, 4, 80, 80)):
                    output = network(state, None, None, player.memory_state)
                    player.memory_state = output['memory_state']
                    reference_state = reference(state, None, None, reference_state)['memory_state']
                player.done = False
                snapshot = dict(player.memory_state)
                namespace = {'model': model, 'player': player, 'torch': torch,
                             'self': SimpleNamespace(player=player)}
                exec(_bootstrap_block(), namespace)
                self.assertFalse(namespace['R'].requires_grad)
                self.assertFalse(namespace['R_intrinsic'].requires_grad)
                self.assertEqual(namespace['w_intrinsic'], 0.0)
                for name, previous in snapshot.items():
                    self.assertIs(player.memory_state[name], previous)
                next_output = network(player.state.unsqueeze(0), None, None, player.memory_state)
                player.memory_state = next_output['memory_state']
                expected = reference(player.state.unsqueeze(0), None, None, reference_state)
                for name in ('value', 'action_logits'):
                    self.assertTrue(torch.equal(next_output[name], expected[name]))
                (output['value'].sum() + output['action_logits'].sum() + next_output['value'].sum()).backward()
                exec(detach_code, namespace)
                if memory:
                    self.assertIsNone(player.memory_state['prev_shared'].grad_fn)
                    self.assertIsNone(player.memory_state['memdiff_sum'].grad_fn)
                else:
                    self.assertFalse(hasattr(network, 'prev_shared'))
                    self.assertFalse(hasattr(network, 'memdiff_sum'))
                # A second rollout must not reuse the already-freed first graph.
                network.zero_grad()
                following = network(player.state.unsqueeze(0), None, None, player.memory_state)
                (following['value'].sum() + following['action_logits'].sum()).backward()


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FrozenFullCompatibilityTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('RL_A3C_FROZEN_MODEL'), 'requires retained Oct31 model.py')
    def test_full_initialization_two_forwards_and_losses_are_seed_equivalent(self):
        frozen_path = Path(os.environ['RL_A3C_FROZEN_MODEL'])
        frozen = _load_module('frozen_ablation_model', frozen_path)
        with patch.dict(sys.modules, {'model': frozen}):
            frozen_loss = _load_module('frozen_ablation_loss', frozen_path.with_name('oracle_loss.py'))
        name = 'A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic'
        args = _args(True)
        args.monitor_s = True
        args.relu_g_const = True
        args.w_restoration_loss = 1.0
        torch.manual_seed(1)
        old = getattr(frozen, name)(4, SimpleNamespace(n=3), args)
        torch.manual_seed(1)
        current = getattr(model, name)(4, SimpleNamespace(n=3), args)
        self.assertEqual(list(old.state_dict()), list(current.state_dict()))
        for key, value in old.state_dict().items():
            self.assertTrue(torch.equal(value, current.state_dict()[key]), key)
        inputs = [torch.zeros(1, 4, 80, 80), torch.ones(1, 4, 80, 80)]
        old_outputs = [old(value, None, None) for value in inputs]
        new_outputs = []
        memory_state = {}
        for value in inputs:
            output = current(value, None, None, memory_state)
            memory_state = output['memory_state']
            new_outputs.append(tuple(output[key] for key in
                                     ('value', 'action_logits', 'hx', 'cx',
                                      'oracle1_prediction', 'value_intrinsic', 'shared_state')))
        for old_output, new_output in zip(old_outputs, new_outputs):
            self.assertEqual(len(old_output), 7)
            for old_value, new_value in zip(old_output, new_output):
                self.assertTrue(torch.equal(old_value, new_value))
        self.assertTrue(torch.equal(old.memdiff_sum, memory_state['memdiff_sum']))
        self.assertEqual((old.memdiff_count, old.memdiff_w, old.memdiff_w_prev),
                         (memory_state['memdiff_count'], memory_state['memdiff_w'], memory_state['memdiff_w_prev']))

        def losses(network, outputs, compute):
            player = SimpleNamespace(
                model=network, rewards=[1.0, -1.0],
                values=[output[0] for output in outputs] + [torch.zeros(1, 1)],
                values_intrinsic=[output[5] for output in outputs] + [torch.zeros(1, 1)],
                log_probs=[torch.log_softmax(output[1], 1)[:, :1] for output in outputs],
                entropies=[torch.zeros(1), torch.zeros(1)],
                x_restoreds=[output[4] for output in outputs],
                shared_states=[output[-1] for output in outputs] + [torch.zeros_like(outputs[-1][-1])],
            )
            return compute(args, player, torch.zeros(1, 1), torch.zeros(1, 1), 1.0)

        expected = losses(old, old_outputs, frozen_loss.compute_oracle_losses)
        actual = losses(current, new_outputs, compute_oracle_losses)
        for expected_value, actual_value in zip(expected[:4], actual[:4]):
            self.assertTrue(torch.equal(expected_value, actual_value))
        self.assertEqual(expected[4], actual[4])


if __name__ == '__main__':
    unittest.main()
