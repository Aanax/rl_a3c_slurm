"""Two-level option-conditioned policy with explicit per-level history.

A shared 64-channel representation feeds option-conditioned level-one
heads and a 32-channel level-two encoder. Level two chooses an option;
its own external/intrinsic critics and oracle do not consume the selected
option. Each level has independent memdiff history on real observations.
Level one uses gamma_memory; level two uses gamma_memory2, which defaults
to gamma_memory when omitted. Branch routing modes remain shared settings.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


from .common import EncoderRules234_2, _feature_memory_diffs
from .one_level import A3CRules2378OracleNoSplitSharedDiffIntrinsicCritic


def _init_level_linear(linear, weight_scale):
    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
    std = 1.0 / math.sqrt(fan_in)
    nn.init.normal_(linear.weight, mean=0.0, std=std)
    linear.bias.data.fill_(0)
    linear.weight.data.mul_(weight_scale)


class A3CRules2378OracleTwoLevel(A3CRules2378OracleNoSplitSharedDiffIntrinsicCritic):
    """Predict option-conditioned actions with two oracle and critic levels.

    Args:
        num_inputs: Observation channels; the standard input is [B, C, 80, 80].
        action_space: Discrete environment action count in action_space.n.
        args: num_options, routing modes, gamma_memory, optional gamma_memory2
            and shared encoder flags.

    The encoder emits s1 [B, 64, 4, 4]; level2_encoder produces
    s2 [B, 32, 4, 4]. Each level concatenates its own memory difference when
    the selected branch mode requests it. Level-one actor, both critics and
    oracle additionally receive the detached option one-hot. Level-two
    actor, critics and oracle read their own routed features without that
    one-hot. Oracle predictions retain target widths 64 and 32 respectively,
    even when memory concatenation doubles input channels.

    The named output extends the common one-level fields with value2,
    option_logits, option, value_intrinsic2, s1, s2 and oracle2_prediction.
    Policy logits are [B, action_count] and [B, num_options]; each value is
    [B, 1], the option index [B, 1]. s1/s2 are detached targets.

    The explicit state combines five level-one fields with memdiff2_sum,
    memdiff2_count, memdiff2_w and memdiff2_w_prev. Enabled memory histories advance
    per forward calculation; only the caller decides to commit a returned
    state on a real observation. Memory never advances implicitly in model
    attributes, and no per-step detach breaks within-rollout gradients.
    """

    predicts_shared_diff = True
    is_oracle_two_level = True

    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378OracleTwoLevel, self).__init__(
            num_inputs, action_space, args
        )
        self.gamma_memory2 = getattr(args, 'gamma_memory2', self.gamma_memory)
        del self.decoder
        self.num_options = getattr(args, 'num_options', 8)
        actor_channels = self._actor_branch_channels()
        critic_channels = self._critic_branch_channels()
        actor_dim = actor_channels * 16
        critic_dim = critic_channels * 16
        s2_channels = 32
        memory_modes = ('concat_memdiff', 'concat_memdiff_raw')
        actor2_channels = s2_channels * (2 if self.actor_input_mode in memory_modes else 1)
        critic2_channels = s2_channels * (2 if self.critic_input_mode in memory_modes else 1)
        self.level2_encoder = EncoderRules234_2()
        self.oracle1_head = nn.Conv2d(
            actor_channels + self.num_options, 64, kernel_size=1,
        )
        self.oracle2_head = nn.Conv2d(actor2_channels, s2_channels, kernel_size=1)
        self._init_branch_conv(self.oracle1_head)
        self._init_branch_conv(self.oracle2_head)
        self.actor_linear = nn.Linear(actor_dim + self.num_options, action_space.n)
        self.critic_linear = nn.Linear(critic_dim + self.num_options, 1)
        self.critic_linear_intrinsic = nn.Linear(actor_dim + self.num_options, 1)
        self.actor_linear2 = nn.Linear(actor2_channels * 16, self.num_options)
        self.critic_linear2 = nn.Linear(critic2_channels * 16, 1)
        self.critic_linear_intrinsic2 = nn.Linear(actor2_channels * 16, 1)
        _init_level_linear(self.actor_linear, 0.01)
        _init_level_linear(self.critic_linear, 1.0)
        _init_level_linear(self.critic_linear_intrinsic, 1.0)
        _init_level_linear(self.actor_linear2, 0.01)
        _init_level_linear(self.critic_linear2, 1.0)
        _init_level_linear(self.critic_linear_intrinsic2, 1.0)

    def _level2_inputs(self, shared, memory_state):
        """Route level-two features and return updated independent history.

        The dedicated gamma_memory2 decays only level-two history. The input
        state and its tensors are neither mutated nor detached.
        """
        next_state = {
            'memdiff2_sum': None, 'memdiff2_count': 0,
            'memdiff2_w': 0.0, 'memdiff2_w_prev': 1.0,
            **memory_state,
        }
        memory_modes = ('concat_memdiff', 'concat_memdiff_raw')
        if self.actor_input_mode not in memory_modes and self.critic_input_mode not in memory_modes:
            return shared, shared, next_state
        (normalized, raw, total, count, weight, previous_weight) = _feature_memory_diffs(
            shared, self.gamma_memory2, next_state.get('memdiff2_sum'),
            next_state.get('memdiff2_count', 0), next_state.get('memdiff2_w', 0.0),
            next_state.get('memdiff2_w_prev', 1.0),
        )
        next_state.update(memdiff2_sum=total, memdiff2_count=count,
                          memdiff2_w=weight, memdiff2_w_prev=previous_weight)
        def branch(mode):
            if mode not in memory_modes:
                return shared
            diff = normalized if mode == 'concat_memdiff' else raw
            return torch.cat([shared, diff], dim=1)
        return branch(self.actor_input_mode), branch(self.critic_input_mode), next_state

    def _option_onehot(self, logits2, option_index=None):
        """Build the option one-hot.

        Args:
            logits2: Option-policy logits.
            option_index: Fixed option index. Sampled from ``logits2`` when omitted.

        Returns:
            Detached one-hot and the option index.
        """
        probs2 = F.softmax(logits2, dim=1)
        if option_index is None:
            if self.training:
                option_index = probs2.multinomial(1)
            else:
                option_index = probs2.argmax(dim=1, keepdim=True)
        else:
            if not torch.is_tensor(option_index):
                option_index = torch.tensor(option_index, device=probs2.device)
            option_index = option_index.to(device=probs2.device, dtype=torch.long)
            option_index = option_index.reshape(probs2.size(0), 1)
        onehot = torch.zeros_like(probs2)
        onehot.scatter_(1, option_index, 1.0)
        return onehot.detach(), option_index

    def _expected_external_value(self, critic_flat, logits2):
        """External value averaged over the option distribution.

        Args:
            critic_flat: Critic features, shape ``[B, C]``.
            logits2: Option-policy logits, shape ``[B, num_options]``.

        Returns:
            Expected external value, shape ``[B, 1]``.
        """
        probs = F.softmax(logits2, dim=1)
        return self.critic_linear(torch.cat([critic_flat, probs], dim=1))

    def _level1_values(self, actor_flat, critic_flat, option_onehot, option_index):
        return (
            self.critic_linear(torch.cat([critic_flat, option_onehot], dim=1)),
            self.critic_linear_intrinsic(torch.cat([actor_flat, option_onehot], dim=1)),
        )

    def _oracle_output(self, actor_feat):
        """Skip the option-conditioned oracle until the one-hot exists.

        Args:
            actor_feat: Routed actor feature map.

        Returns:
            The same map. ``forward`` replaces it with the oracle prediction.
        """
        return actor_feat

    def _level1_outputs(self, actor_flat, critic_flat, option_onehot, option_index):
        value, intrinsic = self._level1_values(actor_flat, critic_flat, option_onehot, option_index)
        return {'value': value, 'value_intrinsic': intrinsic}

    def _oracle1_with_option(self, actor_features, option_onehot):
        """Predict the s1 change from routed actor features and the option.

        Args:
            actor_features: Routed actor map, shape ``[B, actor_channels, H, W]``.
            option_onehot: Detached option one-hot, shape ``[B, num_options]``.

        Returns:
            Predicted s1 change, shape ``[B, 64, H, W]``.
        """
        option_map = option_onehot[:, :, None, None].expand(
            -1, -1, actor_features.size(2), actor_features.size(3),
        )
        return self.oracle1_head(torch.cat([actor_features, option_map], dim=1))

    def forward(self, inputs, hx, cx, memory_state=None, option_index=None, marginal_external=False):
        """Return named outputs for both levels and a fresh nine-field state.

        ``inputs`` contains batched observations; ``hx``/``cx`` are compatibility
        inputs. ``memory_state`` carries both histories without mutation or
        detachment. ``option_index`` fixes the option, or forward selects one.
        Oracle predictions and heads retain gradients; ``s1``/``s2`` are detached
        targets. The caller decides whether to commit returned history.
        Monitoring can append to ``s_values``; ``marginal_external=True`` also
        stores a detached diagnostic in ``marginal_external_value``.
        """
        actor_flat, critic_flat, _, shared, next_state = self._forward_core(inputs, memory_state)
        s2, _, _, _ = self.level2_encoder(shared)
        actor2_features, critic2_features, next_state = self._level2_inputs(s2, next_state)
        actor2_flat = actor2_features.reshape(s2.size(0), -1)
        critic2_flat = critic2_features.reshape(s2.size(0), -1)
        pred_s2 = self.oracle2_head(actor2_features)
        logits2 = self.actor_linear2(actor2_flat)
        value2 = self.critic_linear2(critic2_flat)
        value_intrinsic2 = self.critic_linear_intrinsic2(actor2_flat)
        if marginal_external:
            self.marginal_external_value = self._expected_external_value(
                critic_flat, logits2,
            ).detach()
        # Level-1 heads and oracle 1 see the option. Oracle 2 already ran without it.
        # The selected option is fixed conditioning, not a policy-gradient path.
        option_onehot, option_index = self._option_onehot(logits2, option_index)
        actor_features = actor_flat.reshape(shared.size(0), -1, 4, 4)
        pred_s1 = self._oracle1_with_option(actor_features, option_onehot)
        actor_in = torch.cat([actor_flat, option_onehot], dim=1)
        level1_outputs = self._level1_outputs(
            actor_flat, critic_flat, option_onehot, option_index,
        )
        hx = torch.Tensor([0])
        cx = torch.Tensor([0])
        return {
            **level1_outputs,
            'action_logits': self.actor_linear(actor_in),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': pred_s1,
            'kl': None,
            'memory_state': next_state,
            'value2': value2,
            'option_logits': logits2,
            'option': option_index,
            'value_intrinsic2': value_intrinsic2,
            's1': shared.detach(),
            's2': s2.detach(),
            'oracle2_prediction': pred_s2,
        }


class A3CRules2378OracleTwoLevelNonCompositeCritics(A3CRules2378OracleTwoLevel):
    """Give each option independent external/intrinsic critics at both levels.

    Level one selects V_o(s) from independent heads without option inputs.
    Level two regresses the selected option Q and uses a detached-policy
    expectation for actor/oracle baselines and boundary bootstraps.
    """

    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378OracleTwoLevelNonCompositeCritics, self).__init__(
            num_inputs, action_space, args,
        )
        for name in ('critic_linear', 'critic_linear_intrinsic',
                     'critic_linear2', 'critic_linear_intrinsic2'):
            input_dim = getattr(self, name).in_features
            if name in ('critic_linear', 'critic_linear_intrinsic'):
                input_dim -= self.num_options
            head = nn.Linear(input_dim, self.num_options)
            _init_level_linear(head, 1.0)
            setattr(self, name, head)

    def forward(self, inputs, hx, cx, memory_state=None, option_index=None, marginal_external=False):
        output = super(A3CRules2378OracleTwoLevelNonCompositeCritics, self).forward(
            inputs, hx, cx, memory_state, option_index, marginal_external,
        )
        probs = F.softmax(output['option_logits'], dim=1).detach()
        for key in ('value2', 'value_intrinsic2'):
            output['option_' + key] = output[key]
            output[key] = (output[key] * probs).sum(dim=1, keepdim=True)
        return output

    def _level1_values(self, actor_flat, critic_flat, option_onehot, option_index):
        return (self.critic_linear(critic_flat).gather(1, option_index),
                self.critic_linear_intrinsic(actor_flat).gather(1, option_index))

    def _expected_external_value(self, critic_flat, logits2):
        return (self.critic_linear(critic_flat) * F.softmax(logits2, dim=1)).sum(1, keepdim=True)


class A3CRules2378OracleTwoLevelNonCompositeCriticsL1(A3CRules2378OracleTwoLevel):
    """Use independent option critics at L1 and scalar state critics at L2.

    The original TwoLevel forward retains both scalar L2 critics, the option
    actor and oracle. L1 selection and marginal values share the existing
    NonCompositeCritics implementation; its checkpoints remain separate.
    """

    _level1_values = A3CRules2378OracleTwoLevelNonCompositeCritics._level1_values
    _expected_external_value = A3CRules2378OracleTwoLevelNonCompositeCritics._expected_external_value

    def _level1_outputs(self, actor_flat, critic_flat, option_onehot, option_index):
        external = self.critic_linear(critic_flat)
        intrinsic = self.critic_linear_intrinsic(actor_flat)
        return {'value': external.gather(1, option_index),
                'value_intrinsic': intrinsic.gather(1, option_index),
                'values_by_option': external,
                'values_intrinsic_by_option': intrinsic}

    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378OracleTwoLevelNonCompositeCriticsL1, self).__init__(
            num_inputs, action_space, args,
        )
        for name in ('critic_linear', 'critic_linear_intrinsic'):
            input_dim = getattr(self, name).in_features - self.num_options
            head = nn.Linear(input_dim, self.num_options)
            _init_level_linear(head, 1.0)
            setattr(self, name, head)
