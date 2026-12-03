import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import model


def _load_train_helpers():
    train_path = Path(__file__).resolve().parents[1] / "src" / "loss" / "two_level.py"
    tree = ast.parse(train_path.read_text())
    wanted = {
        "_option_index",
        "activation_bootstrap",
        "option_activation_returns",
        "level2_batch_return_step",
        "oracle_option_target",
        "oracle_two_level_actor_loss",
        "external_advantage_restoration",
    }
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    module = ast.Module(body=functions, type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(module, str(train_path), "exec"), namespace)
    return namespace


_HELPERS = _load_train_helpers()
activation_bootstrap = _HELPERS["activation_bootstrap"]
option_activation_returns = _HELPERS["option_activation_returns"]
level2_batch_return_step = _HELPERS["level2_batch_return_step"]
oracle_option_target = _HELPERS["oracle_option_target"]
oracle_two_level_actor_loss = _HELPERS["oracle_two_level_actor_loss"]
external_advantage_restoration = _HELPERS["external_advantage_restoration"]


def _args(num_options):
    return SimpleNamespace(
        monitor_s=False,
        use_rmsnorm=False,
        num_options=num_options,
        actor_input_mode="shared",
        critic_input_mode="shared",
        gamma_memory=0.0,
        hidden_size=32,
    )


def _walk_activation_returns(rewards, option_ids, gamma, batch_tail, plugs):
    num_options = max(option_ids) + 1
    active = [False] * num_options
    returns = [None] * num_options
    step_returns = [None] * len(rewards)
    n_steps = len(rewards)
    for index in reversed(range(n_steps)):
        option_id = option_ids[index]
        bootstrap = None
        if not active[option_id]:
            bootstrap = activation_bootstrap(
                index, n_steps, batch_tail, plugs,
            )
        step_returns[index] = option_activation_returns(
            active, returns, option_id, rewards[index], gamma, bootstrap,
        ).clone()
    return step_returns


class OracleTwoLevelTest(unittest.TestCase):
    def test_option_onehot_conditions_level1_heads_and_not_the_decoder(self):
        num_options = 4
        net = model.A3CRules2378OracleTwoLevel(1, SimpleNamespace(n=3), _args(num_options))
        parameter_names = [name for name, _parameter in net.named_parameters()]
        self.assertFalse(any("beta" in name for name in parameter_names))
        self.assertEqual(net.level2_encoder.conv1.in_channels, 64)
        self.assertEqual(net.level2_encoder.conv1.out_channels, 32)
        self.assertEqual(net.actor_linear2.in_features, 32 * 4 * 4)
        self.assertEqual(net.critic_linear2.in_features, 32 * 4 * 4)
        self.assertEqual(net.actor_linear.in_features, 64 * 4 * 4 + num_options)
        self.assertEqual(net.critic_linear.in_features, 64 * 4 * 4 + num_options)
        self.assertEqual(
            net.critic_linear_intrinsic.in_features,
            64 * 4 * 4 + num_options,
        )

        net.eval()
        net.actor_linear2.weight.data.zero_()
        net.actor_linear2.bias.data.zero_()
        net.critic_linear.weight.data.zero_()
        net.critic_linear.bias.data.zero_()
        net.critic_linear.weight.data[0, -num_options:] = torch.arange(
            num_options, dtype=net.critic_linear.weight.dtype
        )
        observation = torch.zeros(1, 1, 80, 80)

        def forward_option(option_index):
            net.actor_linear2.bias.data.zero_()
            net.actor_linear2.bias.data[option_index] = 10.0
            return net(observation, None, None)

        with torch.no_grad():
            option0 = forward_option(0)
            option2 = forward_option(2)

        self.assertEqual(int(option0['option'].item()), 0)
        self.assertEqual(int(option2['option'].item()), 2)
        self.assertAlmostEqual(float(option0['value'].item()), 0.0)
        self.assertAlmostEqual(float(option2['value'].item()), 2.0)
        net.oracle1_head.weight.data.zero_()
        net.oracle1_head.bias.data.zero_()
        for option_id in range(num_options):
            net.oracle1_head.weight.data[0, 64 + option_id, 0, 0] = float(option_id)
        with torch.no_grad():
            oracle0 = forward_option(0)
            oracle2 = forward_option(2)
        self.assertAlmostEqual(float(oracle0['oracle1_prediction'][0, 0, 0, 0].item()), 0.0)
        self.assertAlmostEqual(float(oracle2['oracle1_prediction'][0, 0, 0, 0].item()), 2.0)
        self.assertTrue(torch.equal(option0['oracle2_prediction'], option2['oracle2_prediction']))

    def test_option_return_covers_only_that_option(self):
        gamma = 0.5
        rewards = [torch.tensor([[float(value)]]) for value in (1.0, 2.0, 3.0, 4.0, 5.0)]
        option_ids = [0, 0, 1, 1, 1]
        returns = _walk_activation_returns(
            rewards,
            option_ids,
            gamma,
            torch.tensor([[10.0]]),
            [None, torch.tensor([[0.0]]), None, None, None],
        )

        self.assertAlmostEqual(float(returns[1].item()), 2.0)
        self.assertAlmostEqual(float(returns[0].item()), 1.0 + gamma * 2.0)
        option1_start = (
            3.0 + gamma * 4.0 + gamma ** 2 * 5.0 + gamma ** 3 * 10.0
        )
        self.assertAlmostEqual(float(returns[2].item()), option1_start)
        self.assertNotAlmostEqual(float(returns[0].item()), option1_start)

    def test_two_step_and_three_step_options_do_not_share_rewards(self):
        gamma = 0.25
        two_step = _walk_activation_returns(
            [torch.tensor([[1.0]]), torch.tensor([[2.0]]), torch.tensor([[9.0]])],
            [4, 4, 7],
            gamma,
            torch.tensor([[0.0]]),
            [None, torch.tensor([[0.0]]), None],
        )
        self.assertAlmostEqual(float(two_step[1].item()), 2.0)
        self.assertAlmostEqual(float(two_step[0].item()), 1.0 + gamma * 2.0)

        three_step = _walk_activation_returns(
            [torch.tensor([[3.0]]), torch.tensor([[4.0]]), torch.tensor([[5.0]])],
            [1, 1, 1],
            gamma,
            torch.tensor([[8.0]]),
            [None, None, None],
        )
        self.assertAlmostEqual(float(three_step[2].item()), 5.0 + gamma * 8.0)
        self.assertAlmostEqual(
            float(three_step[0].item()),
            3.0 + gamma * 4.0 + gamma ** 2 * 5.0 + gamma ** 3 * 8.0,
        )

    def test_actor_losses_use_internal_and_option_advantages(self):
        log_prob1 = torch.tensor([[-0.2]], requires_grad=True)
        log_prob2 = torch.tensor([[-0.4]], requires_grad=True)
        advantage_int = torch.tensor([[2.0]])
        advantage2 = torch.tensor([[3.0]])
        entropy1 = torch.tensor([0.5])
        entropy2 = torch.tensor([0.25])
        policy1, policy2 = oracle_two_level_actor_loss(
            log_prob1, advantage_int, entropy1,
            log_prob2, advantage2, entropy2, entropy_coef=0.1,
        )
        self.assertTrue(torch.allclose(
            policy1, -(log_prob1 * advantage_int) - 0.1 * entropy1
        ))
        self.assertTrue(torch.allclose(
            policy2, -(log_prob2 * advantage2) - 0.1 * entropy2
        ))
        policy1.sum().backward()
        self.assertTrue(torch.allclose(log_prob1.grad, -advantage_int))

    def test_restoration_is_scaled_by_the_external_advantage(self):
        cosine_loss = torch.tensor(-0.25)
        advantage_ext = torch.tensor(4.0)
        term = external_advantage_restoration(cosine_loss, advantage_ext, 2.0)
        self.assertAlmostEqual(float(term.item()), -2.0)

    def test_bootstrap_option_index_conditions_level1_critics(self):
        num_options = 4
        net = model.A3CRules2378OracleTwoLevel(1, SimpleNamespace(n=3), _args(num_options))
        net.train()
        net.actor_linear2.weight.data.zero_()
        net.actor_linear2.bias.data.zero_()
        net.actor_linear2.bias.data[0] = 10.0
        for head in (net.critic_linear, net.critic_linear_intrinsic):
            head.weight.data.zero_()
            head.bias.data.zero_()
            head.weight.data[0, -num_options:] = torch.arange(
                num_options, dtype=head.weight.dtype,
            )
        observation = torch.zeros(1, 1, 80, 80)

        output = net(
            observation, None, None, option_index=torch.tensor([[2]]),
        )

        self.assertEqual(int(output['option'].item()), 2)
        self.assertAlmostEqual(float(output['value'].item()), 2.0)
        self.assertAlmostEqual(float(output['value_intrinsic'].item()), 2.0)

    def test_external_bootstrap_averages_over_the_option_policy(self):
        num_options = 4
        net = model.A3CRules2378OracleTwoLevel(1, SimpleNamespace(n=3), _args(num_options))
        net.eval()
        net.actor_linear2.weight.data.zero_()
        net.actor_linear2.bias.data.zero_()
        net.actor_linear2.bias.data[3] = 20.0
        net.critic_linear.weight.data.zero_()
        net.critic_linear.bias.data.zero_()
        net.critic_linear.weight.data[0, -num_options:] = torch.arange(
            num_options, dtype=net.critic_linear.weight.dtype,
        )
        observation = torch.zeros(1, 1, 80, 80)

        output = net(
            observation, None, None,
            option_index=torch.tensor([[2]]),
            marginal_external=True,
        )

        self.assertAlmostEqual(float(output['value'].item()), 2.0)
        self.assertAlmostEqual(float(net.marginal_external_value.item()), 3.0, places=4)

    def test_level2_return_crosses_option_boundaries(self):
        gamma = 0.5
        rewards = [torch.tensor([[1.0]]), torch.tensor([[2.0]]), torch.tensor([[3.0]])]
        running = torch.tensor([[10.0]])
        for reward in reversed(rewards):
            running = level2_batch_return_step(running, reward, gamma)
        self.assertAlmostEqual(
            float(running.item()),
            1.0 + gamma * 2.0 + gamma ** 2 * 3.0 + gamma ** 3 * 10.0,
        )

    def test_train_level2_return_runs_through_the_batch(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "loss" / "two_level.py").read_text()
        trainer_source = (Path(__file__).resolve().parents[1] / "src" / "trainer" / "two_level.py").read_text()
        self.assertIn("external_batch_tail = player.values[-1].detach()", source)
        self.assertIn("R2 = player.values2[-1].detach()", source)
        self.assertNotIn("R1_critic", source)
        self.assertIn("R1 = option_activation_returns(", source)
        self.assertIn("advantage = R1 - player.values[i]", source)
        self.assertNotIn("marginal_external=True", source)
        self.assertIn(
            "R2 = args.gamma2 * R2 + (1.0 - args.gamma) * R1", source,
        )
        self.assertNotIn("args.gamma * level2_reward", source)
        self.assertIn("option_index=player.actions2[-1]", trainer_source)

    def test_oracle_target_is_zero_at_option_end(self):
        gamma = 0.5
        deltas = [torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([3.0])]
        ended_flags = [False, True, False]
        running = torch.tensor([10.0])
        targets = [None] * len(deltas)
        for index in reversed(range(len(deltas))):
            running = oracle_option_target(
                running,
                deltas[index],
                gamma,
                ended_flags[index],
            )
            targets[index] = running.clone()

        self.assertTrue(torch.equal(targets[2], torch.tensor([gamma * 10.0 + 3.0])))
        self.assertTrue(torch.equal(targets[1], torch.zeros(1)))
        self.assertTrue(torch.equal(targets[0], deltas[0]))

    def test_oracle_target_uses_the_finished_option_prediction(self):
        delta = torch.tensor([2.0])
        plug = torch.tensor([4.0])
        ended = oracle_option_target(
            torch.tensor([99.0]), delta, 0.5, True, plug,
        )
        self.assertTrue(torch.equal(ended, torch.tensor([0.5 * 4.0 + 2.0])))

    def test_option_return_uses_the_finished_option_value(self):
        gamma = 0.5
        active = [False]
        returns = [None]
        ended = option_activation_returns(
            active,
            returns,
            0,
            torch.tensor([[1.0]]),
            gamma,
            torch.tensor([[8.0]]),
        )
        self.assertAlmostEqual(float(ended.item()), 1.0 + gamma * 8.0)

    def test_paused_option_discounts_without_the_other_reward(self):
        gamma = 0.5
        returns = _walk_activation_returns(
            [torch.tensor([[1.0]]), torch.tensor([[100.0]]), torch.tensor([[3.0]])],
            [0, 1, 0],
            gamma,
            torch.tensor([[0.0]]),
            [None, torch.tensor([[0.0]]), None],
        )
        self.assertAlmostEqual(float(returns[2].item()), 3.0)
        self.assertAlmostEqual(float(returns[1].item()), 100.0)
        self.assertAlmostEqual(
            float(returns[0].item()), 1.0 + gamma * gamma * 3.0,
        )

    def test_activation_bootstrap_requires_a_plug_before_the_batch_tail(self):
        with self.assertRaises(ValueError):
            activation_bootstrap(0, 2, torch.tensor([[1.0]]), [None, None])

    def test_oracle_activation_discounts_its_own_delta(self):
        gamma = 0.5
        deltas = [torch.tensor([1.0]), torch.tensor([10.0]), torch.tensor([3.0])]
        returns = _walk_activation_returns(
            deltas,
            [0, 1, 0],
            gamma,
            torch.tensor([0.0]),
            [None, torch.tensor([0.0]), None],
        )
        self.assertTrue(torch.equal(returns[2], torch.tensor([3.0])))
        self.assertTrue(torch.equal(returns[1], torch.tensor([10.0])))
        self.assertTrue(torch.equal(
            returns[0], torch.tensor([1.0 + gamma * gamma * 3.0]),
        ))

    def test_zero_oracle_gamma_keeps_only_the_step_delta(self):
        deltas = [torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([4.0])]
        returns = _walk_activation_returns(
            deltas,
            [0, 1, 0],
            0.0,
            torch.tensor([9.0]),
            [None, torch.tensor([8.0]), None],
        )
        self.assertTrue(torch.equal(returns[0], deltas[0]))
        self.assertTrue(torch.equal(returns[1], deltas[1]))
        self.assertTrue(torch.equal(returns[2], deltas[2]))

    def test_oracle_target_keeps_a_vector_shape_when_the_option_ends(self):
        ended = oracle_option_target(
            torch.ones(1, 2, 2), torch.full((1, 2, 2), 3.0), 0.75, True,
        )
        self.assertTrue(torch.equal(ended, torch.zeros(1, 2, 2)))
        self.assertFalse(ended.requires_grad)

    def test_train_cuts_oracle_target_at_option_end(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "loss" / "two_level.py").read_text()
        trainer_source = (Path(__file__).resolve().parents[1] / "src" / "trainer" / "two_level.py").read_text()
        self.assertIn("oracle_bootstrap = model_output['oracle1_prediction'].detach()", trainer_source)
        self.assertIn("G_t = oracle_option_target(", source)
        self.assertIn("player.option_end_oracle[i]", source)
        self.assertNotIn("G_t = option_activation_returns(", source)
        self.assertIn("oracle_option_target(", source)
        self.assertIn("player.done and i + 1 == len(player.rewards)", source)

    def test_hidden_state_oracles_match_s1_and_s2(self):
        net = model.A3CRules2378OracleTwoLevel(
            1, SimpleNamespace(n=3), _args(4),
        )
        self.assertTrue(net.predicts_shared_diff)
        self.assertFalse(any(
            name.startswith("decoder") for name, _parameter in net.named_parameters()
        ))
        observation = torch.ones(1, 1, 80, 80)
        first = net(observation, None, None, option_index=0)
        second = net(observation, None, None, option_index=3)
        self.assertEqual(tuple(first['oracle1_prediction'].shape), (1, 64, 4, 4))
        self.assertEqual(tuple(first['s1'].shape), (1, 64, 4, 4))
        self.assertEqual(tuple(first['s2'].shape), tuple(first['oracle2_prediction'].shape))
        self.assertEqual(tuple(first['oracle2_prediction'].shape), (1, 32, 4, 4))
        self.assertEqual(net.oracle2_head.in_channels, 32)
        self.assertEqual(int(first['option'].item()), 0)
        self.assertEqual(int(second['option'].item()), 3)
        self.assertEqual(tuple(first['value_intrinsic2'].shape), (1, 1))
        self.assertTrue(torch.equal(first['value_intrinsic2'], second['value_intrinsic2']))
        self.assertEqual(
            net.critic_linear_intrinsic2.in_features,
            net.critic_linear2.in_features,
        )
        self.assertTrue(torch.equal(first['s1'], second['s1']))
        self.assertTrue(torch.equal(first['s2'], second['s2']))
        option_delta = (
            net.oracle1_head.weight[:, 64, 0, 0]
            - net.oracle1_head.weight[:, 67, 0, 0]
        ).view(1, 64, 1, 1)
        self.assertTrue(torch.allclose(
            first['oracle1_prediction'] - second['oracle1_prediction'], option_delta.expand_as(first['oracle1_prediction']),
            atol=1e-6, rtol=1e-5,
        ))
        self.assertTrue(torch.equal(first['oracle2_prediction'], second['oracle2_prediction']))
        self.assertFalse(first['s1'].requires_grad)
        self.assertFalse(first['s2'].requires_grad)
        self.assertTrue(first['oracle1_prediction'].requires_grad)
        self.assertTrue(first['oracle2_prediction'].requires_grad)

        concat_args = _args(4)
        concat_args.actor_input_mode = "concat"
        concat_args.critic_input_mode = "concat"
        concat_net = model.A3CRules2378OracleTwoLevel(
            1, SimpleNamespace(n=3), concat_args,
        )
        concat_out = concat_net(observation, None, None, option_index=1)
        self.assertEqual(tuple(concat_out['oracle1_prediction'].shape), (1, 64, 4, 4))
        self.assertEqual(tuple(concat_out['oracle2_prediction'].shape), (1, 32, 4, 4))
        self.assertEqual(tuple(concat_out['s2'].shape), (1, 32, 4, 4))

    def test_oracle_gradients_reach_the_shared_encoder(self):
        net = model.A3CRules2378OracleTwoLevel(
            1, SimpleNamespace(n=3), _args(4),
        )
        for module in net.shared_encoder.modules():
            if isinstance(module, torch.nn.Conv2d) and module.bias is not None:
                module.bias.data.fill_(0.1)
        observation = torch.ones(1, 1, 80, 80)
        output = net(observation, None, None, option_index=0)
        pred_s1 = output['oracle1_prediction']
        pred_s1.sum().backward()
        self.assertIsNotNone(net.shared_encoder.conv1.weight.grad)
        self.assertTrue(torch.any(net.shared_encoder.conv1.weight.grad != 0))
        net.zero_grad()
        memory = {name: value.detach() if torch.is_tensor(value) else value
                  for name, value in output['memory_state'].items()}
        net.level2_encoder.conv1.bias.data.fill_(0.1)
        pred_s2 = net(observation, None, None, memory_state=memory, option_index=0)['oracle2_prediction']
        pred_s2.sum().backward()
        self.assertIsNotNone(net.shared_encoder.conv1.weight.grad)
        self.assertTrue(torch.any(net.shared_encoder.conv1.weight.grad != 0))

    def test_train_level2_actor_uses_internal_advantage(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "loss" / "two_level.py").read_text()
        trainer_source = (Path(__file__).resolve().parents[1] / "src" / "trainer" / "two_level.py").read_text()
        self.assertIn("advantage_intrinsic2.detach()", source)
        self.assertNotIn("(advantage2 + advantage_intrinsic2).detach()", source)
        self.assertIn("delta2 = advantage2.detach()", source)
        self.assertIn("delta_t + delta2", source)
        self.assertIn("R_intrinsic2, oracle_r2, args.gamma2", source)
        self.assertIn("(1.0 - args.gamma2) * cosine_const2", source)

    def test_train_oracle_targets_use_hidden_states(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "loss" / "two_level.py").read_text()
        trainer_source = (Path(__file__).resolve().parents[1] / "src" / "trainer" / "two_level.py").read_text()
        self.assertIn("player.s1_states[i + 1] - player.s1_states[i]", source)
        self.assertIn("player.s2_states[i + 1] - player.s2_states[i]", source)
        self.assertIn(
            "player.s1_states[i + 1] - player.s1_states[i],\n"
            "            args.gamma_oracle,",
            source,
        )
        self.assertIn(
            "player.s2_states[i + 1] - player.s2_states[i],\n"
            "            args.gamma_oracle2,",
            source,
        )
        self.assertIn(
            "cosine2, delta2, args.w_restoration_loss",
            source,
        )

    def test_external_critic_uses_option_activation(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "loss" / "two_level.py").read_text()
        trainer_source = (Path(__file__).resolve().parents[1] / "src" / "trainer" / "two_level.py").read_text()
        player_source = (
            Path(__file__).resolve().parents[1] / "src" / "agent" / "two_level.py"
        ).read_text()
        self.assertIn("player.option_end_values", source)
        self.assertIn("player.option_end_intrinsic", source)
        self.assertIn("player.option_end_oracle", source)
        self.assertIn("activation_bootstrap(", source)
        self.assertIn("option_end_values[-1] = output['value'].detach()", player_source)
        self.assertNotIn("R1_critic", source)
        self.assertNotIn("gae_intrinsic = option_truncated_gae(", source)
        self.assertNotIn("delta_t_intrinsic = level1_option_delta(", source)
        self.assertIn("def _remember_finished_option(", player_source)
        self.assertIn("option_index=finished_option", player_source)


if __name__ == "__main__":
    unittest.main()
