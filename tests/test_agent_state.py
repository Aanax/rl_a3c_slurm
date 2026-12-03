from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import model
import eval as evaluation
from agent import BaseAgent, LegacyAgent, OneLevelAgent, TwoLevelAgent, agent_class_for_model
from trainer.one_level import bootstrap_model as bootstrap_one_level
from trainer.two_level import bootstrap_model as bootstrap_two_level


class Environment:
    action_space = SimpleNamespace(n=3)

    def __init__(self, done_after=2):
        self.done_after = done_after
        self.actions = []

    def reset(self):
        self.steps = 0
        return np.full((4, 80, 80), 0.2, dtype=np.float32)

    def step(self, action):
        self.actions.append(action)
        self.steps += 1
        return np.full((4, 80, 80), self.steps / 10, dtype=np.float32), 2.0, self.steps == self.done_after, {}


class AgentStateTest(unittest.TestCase):
    def _agent(self, two_level, done_after=2):
        torch.manual_seed(11)
        args = SimpleNamespace(hidden_size=32, monitor_s=False, use_rmsnorm=False,
                               num_options=2, actor_input_mode='concat_memdiff',
                               critic_input_mode='concat_memdiff', gamma_memory=0.5)
        cls = model.A3CRules2378OracleTwoLevel if two_level else model.A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic
        net = cls(4, Environment.action_space, args)
        net.eval()
        env = Environment(done_after)
        agent_type = TwoLevelAgent if two_level else OneLevelAgent
        return agent_type(net, env, args, torch.from_numpy(env.reset()))

    def test_selection_and_public_legacy_import(self):
        from player_util import Agent
        self.assertIs(Agent, LegacyAgent)
        for two_level in (False, True):
            agent = self._agent(two_level)
            self.assertIsInstance(agent, BaseAgent)
            self.assertIs(agent_class_for_model(agent.model), type(agent))
        for cls in (model.Hierarchial, model.Hierarchial_memory, model.Hierarchial_memory_memrelu):
            self.assertIs(agent_class_for_model(Mock(spec=cls)), LegacyAgent)

    def test_real_steps_capture_terminal_targets_before_reset(self):
        for two_level in (False, True):
            with self.subTest(two_level=two_level):
                agent = self._agent(two_level)
                agent.action_train()
                prior = agent.memory_state
                self.assertEqual(prior['memdiff_count'], 1)
                if two_level:
                    self.assertEqual(prior['memdiff2_count'], 1)
                agent.action_train()
                self.assertEqual(agent.memory_state, {})
                self.assertEqual(prior['memdiff_count'], 1)
                self.assertEqual(agent.rewards, [1, 1])
                self.assertEqual(len(agent.env.actions), 2)
                self.assertFalse(hasattr(agent.model, 'memdiff_sum'))
                if two_level:
                    self.assertEqual(len(agent.s1_states), 3)
                    self.assertEqual(len(agent.s2_states), 3)
                    self.assertTrue(torch.equal(agent.s1_states[-1], torch.zeros_like(agent.s1_states[-1])))
                else:
                    self.assertEqual(len(agent.shared_states), 3)
                    terminal = agent.model.terminal_next_shared(agent.state.unsqueeze(0))
                    self.assertTrue(torch.equal(agent.shared_states[-1], terminal))

    def test_frozen_intrinsic_head_is_still_an_emitted_intrinsic_critic(self):
        agent = self._agent(False, done_after=4)
        for part in (agent.model.shared_encoder, agent.model.critic_linear_intrinsic):
            for parameter in part.parameters():
                parameter.requires_grad_(False)
        agent.action_train()
        self.assertTrue(agent.has_intrinsic_critic)
        self.assertFalse(agent.values_intrinsic[-1].requires_grad)

    def test_probes_do_not_commit_and_detach_only_breaks_the_next_rollout(self):
        for two_level in (False, True):
            with self.subTest(two_level=two_level):
                agent = self._agent(two_level, done_after=4)
                agent.action_train()
                prior = agent.memory_state
                bootstrap = bootstrap_two_level if two_level else bootstrap_one_level
                first = bootstrap(agent)
                second = bootstrap(agent)
                self.assertIs(agent.memory_state, prior)
                self.assertEqual(prior['memdiff_count'], 1)
                self.assertTrue(torch.equal(first['value'], second['value']))
                self.assertEqual(first['memory_state']['memdiff_count'], 2)
                head = agent.model.oracle1_head if two_level else agent.model.shared_future_delta_head
                with patch.object(head, 'forward', side_effect=RuntimeError('probe failure')):
                    with self.assertRaisesRegex(RuntimeError, 'probe failure'):
                        bootstrap(agent)
                self.assertIs(agent.memory_state, prior)
                self.assertTrue(prior['memdiff_sum'].requires_grad)
                agent.clear_actions()
                self.assertIs(agent.memory_state, prior)
                agent.detach_memory()
                for key, value in agent.memory_state.items():
                    if torch.is_tensor(value):
                        self.assertFalse(value.requires_grad)
                        self.assertTrue(torch.equal(value, prior[key]))
                self.assertTrue(prior['memdiff_sum'].requires_grad)

    def test_two_level_option_probe_uses_pre_real_state_without_an_extra_commit(self):
        agent = self._agent(True, done_after=4)
        with torch.no_grad():
            agent.model.actor_linear2.weight.zero_()
            agent.model.actor_linear2.bias[:] = torch.tensor([100.0, 0.0])
        agent.action_train()
        prior = agent.memory_state
        with torch.no_grad():
            expected = agent.model(agent.state.unsqueeze(0), agent.hx, agent.cx,
                                   memory_state=prior, option_index=0)
            agent.model.actor_linear2.bias[:] = torch.tensor([0.0, 100.0])
        agent.action_train()
        self.assertEqual([int(value.item()) for value in agent.actions2], [0, 1])
        self.assertEqual(agent.memory_state['memdiff_count'], 2)
        self.assertEqual(agent.memory_state['memdiff2_count'], 2)
        self.assertEqual(prior['memdiff_count'], 1)
        self.assertTrue(torch.equal(agent.option_end_values[0], expected['value']))
        self.assertTrue(torch.equal(agent.option_end_oracle[0], expected['oracle1_prediction']))

    def test_agent_test_actions_and_raw_evaluation_carry_and_reset_state(self):
        for two_level in (False, True):
            with self.subTest(two_level=two_level):
                agent = self._agent(two_level)
                agent.action_test()
                agent.action_test()
                self.assertEqual(agent.memory_state['memdiff_count'], 2)
                agent.state = torch.from_numpy(agent.env.reset())
                agent.action_test()
                self.assertEqual(agent.memory_state['memdiff_count'], 1)
                counts = []
                hook = agent.model.register_forward_hook(
                    lambda module, inputs, output: counts.append(output['memory_state']['memdiff_count']))
                try:
                    args = SimpleNamespace(gpu_id=-1, num_episodes=2, max_episode_length=2,
                                           render=False, render_freq=1)
                    episodes = evaluation.run_evaluation(agent.model, agent.env, args)
                finally:
                    hook.remove()
                self.assertEqual(counts, [1, 2, 1, 2])
                np.testing.assert_array_equal(episodes[0]['Vs'], episodes[1]['Vs'])
                self.assertEqual(episodes[0]['Q11s'].shape, (2, 3))
                if two_level:
                    self.assertEqual(episodes[0]['Q22s'].shape, (2, 2))
                    self.assertEqual(episodes[0]['Vs_intrinsic2'].shape, (2, 1))


if __name__ == '__main__':
    unittest.main()
