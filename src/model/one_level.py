"""Single-level policies with named outputs and explicit recurrent state.

All supported forwards return value/action_logits/hx/cx, oracle1_prediction,
value_intrinsic, kl and memory_state. Missing optional heads are None.
FutureShared variants also expose detached shared_state for target building.
The basic models are stateless; temporal-routing mixins consume/return a
five-field dictionary owned by the Agent. Diagnostics s_values remain
model-owned and can be appended during monitored forwards.

Mixins compose topology rather than changing the public forward interface:
shared-feature routing selects head inputs, split encoders project each
branch, intrinsic critics add a value head, and FutureShared changes the
oracle target space from observations to shared-feature deltas.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


from .common import (
    RMSNorm, EncoderRules234, EncoderRules234_2, EncoderRules234_2_mem,
    DecoderRules234, DecoderRules234FC, _feature_memory_diffs,
)


class A3CRules2378(nn.Module):
    """Predict a policy and external value through a shared encoder and FC layer."""
    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378, self).__init__()
        self.hidden_size = args.hidden_size
        self.monitor_s = getattr(args, 'monitor_s', False)
        if self.monitor_s:
            self.s_values = []

        use_rmsnorm = getattr(args, 'use_rmsnorm', False)
        self.encoder = EncoderRules234(num_inputs, latent_dim_conv=64, use_rmsnorm=use_rmsnorm)

        num_outputs = action_space.n
        # Rule 7: relu-fc
        self.fc = nn.Linear(1024, self.hidden_size)
        # Rule 8: linear value&actor heads
        self.critic_linear = nn.Linear(self.hidden_size, 1)
        self.actor_linear = nn.Linear(self.hidden_size, num_outputs)

        # Custom initialization for fc
        fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(self.fc.weight)
        fan = (fan_in + fan_out) / 2
        gain = nn.init.calculate_gain("relu")
        std = gain / math.sqrt(fan)
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            self.fc.weight.uniform_(-bound, bound)
        self.fc.bias.data.fill_(0)

        # Heads initialization Rule 8: gaussian init with only fan_in
        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

        self.train()

    def forward(self, inputs, hx, cx, memory_state=None):
        """Return named policy/value outputs for batched observations.

        ``hx`` and ``cx`` are compatibility inputs; this model returns dummy
        recurrent tensors and an empty ``memory_state``. Optional monitoring
        appends detached features to ``s_values``.
        """
        x, _, _, _ = self.encoder(inputs)
        s = x.view(x.size(0), -1)

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])

        # Rule 7: relu-fc
        x = F.relu(self.fc(s))

        # Rule 8: linear heads
        return {
            'value': self.critic_linear(x),
            'action_logits': self.actor_linear(x),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': None,
            'value_intrinsic': None,
            'kl': None,
            'memory_state': {},
        }


class A3CRules2378_nofc(nn.Module):
    """Predict a policy and external value directly from encoder features."""
    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378_nofc, self).__init__()
        self.monitor_s = getattr(args, 'monitor_s', False)
        if self.monitor_s:
            self.s_values = []

        use_rmsnorm = getattr(args, 'use_rmsnorm', False)
        self.encoder = EncoderRules234(num_inputs, latent_dim_conv=64, use_rmsnorm=use_rmsnorm)

        num_outputs = action_space.n
        # No fc layer - connect directly to heads from encoder output (1024)
        # Rule 8: linear value&actor heads
        self.critic_linear = nn.Linear(1024, 1)
        self.actor_linear = nn.Linear(1024, num_outputs)

        # Heads initialization Rule 8: gaussian init with only fan_in
        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

        self.train()

    def forward(self, inputs, hx, cx, memory_state=None):
        """Return named policy/value outputs for batched observations.

        ``hx`` and ``cx`` are compatibility inputs; this model returns dummy
        recurrent tensors and an empty ``memory_state``. Optional monitoring
        appends detached features to ``s_values``.
        """
        x, _, _, _ = self.encoder(inputs)

        s = x.view(x.size(0), -1)

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])

        # No fc layer - directly to heads
        # Rule 8: linear heads
        return {
            'value': self.critic_linear(s),
            'action_logits': self.actor_linear(s),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': None,
            'value_intrinsic': None,
            'kl': None,
            'memory_state': {},
        }



class A3CRules2378Oracle(A3CRules2378):
    """Add an observation decoder to shared encoder policy and value heads.

    The decoder reads encoder features directly; loss computation is external.
    Forward returns its prediction under ``oracle1_prediction``.
    """
    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378Oracle, self).__init__(num_inputs, action_space, args)
        self.hidden_size = args.hidden_size
        self.monitor_s = getattr(args, 'monitor_s', False)
        if self.monitor_s:
            self.s_values = []

        use_rmsnorm = getattr(args, 'use_rmsnorm', False)
        self.encoder = EncoderRules234(num_inputs, latent_dim_conv=64, use_rmsnorm=use_rmsnorm)
        self.decoder = DecoderRules234(num_inputs, use_rmsnorm=use_rmsnorm)

        num_outputs = action_space.n
        # Oracle path: actor/critic/decoder consume encoder features directly.
        self.critic_linear = nn.Linear(1024, 1)
        self.actor_linear = nn.Linear(1024, num_outputs)

        # Heads initialization Rule 8: gaussian init with only fan_in
        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

        self.train()

    def forward(self, inputs, hx, cx, memory_state=None):
        """Return named policy/value outputs for batched observations.

        ``hx`` and ``cx`` are compatibility inputs; this model returns dummy
        recurrent tensors and an empty ``memory_state``. Optional monitoring
        appends detached features to ``s_values``.
        """
        x, _, _, _ = self.encoder(inputs)

        s = x.view(x.size(0), -1)

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        x_restored = self.decoder(x)

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])

        return {
            'value': self.critic_linear(s),
            'action_logits': self.actor_linear(s),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': x_restored,
            'value_intrinsic': None,
            'kl': None,
            'memory_state': {},
        }


class A3CRules2378OracleFC(A3CRules2378Oracle):
    """Predict policy, value and reconstructed observations from FC features."""
    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378OracleFC, self).__init__(num_inputs, action_space, args)
        num_outputs = action_space.n
        self.fc = nn.Linear(1024, self.hidden_size)
        self.critic_linear = nn.Linear(self.hidden_size, 1)
        self.actor_linear = nn.Linear(self.hidden_size, num_outputs)
        self.decoder = DecoderRules234FC(self.hidden_size, num_inputs)

        fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(self.fc.weight)
        fan = (fan_in + fan_out) / 2
        gain = nn.init.calculate_gain("relu")
        std = gain / math.sqrt(fan)
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            self.fc.weight.uniform_(-bound, bound)
        self.fc.bias.data.fill_(0)

        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

    def forward(self, inputs, hx, cx, memory_state=None):
        """Return named policy/value outputs for batched observations.

        ``hx`` and ``cx`` are compatibility inputs; this model returns dummy
        recurrent tensors and an empty ``memory_state``. Optional monitoring
        appends detached features to ``s_values``.
        """
        x, _, _, _ = self.encoder(inputs)
        s = x.view(x.size(0), -1)

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])

        x = F.relu(self.fc(s))
        x_restored = self.decoder(x)

        return {
            'value': self.critic_linear(x),
            'action_logits': self.actor_linear(x),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': x_restored,
            'value_intrinsic': None,
            'kl': None,
            'memory_state': {},
        }


class A3CRules2378OracleIntrinsicCritic(A3CRules2378Oracle):
    """Add an intrinsic value head to the encoder-based oracle model."""
    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378OracleIntrinsicCritic, self).__init__(num_inputs, action_space, args)
        self.critic_linear_intrinsic = nn.Linear(1024, 1)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.critic_linear_intrinsic.weight)
        std = 1.0 / math.sqrt(fan_in)
        nn.init.normal_(self.critic_linear_intrinsic.weight, mean=0.0, std=std)
        self.critic_linear_intrinsic.bias.data.fill_(0)
        self.critic_linear_intrinsic.weight.data.mul_(1.0)

    def forward(self, inputs, hx, cx, memory_state=None):
        """Return named policy/value outputs for batched observations.

        ``hx`` and ``cx`` are compatibility inputs; this model returns dummy
        recurrent tensors and an empty ``memory_state``. Optional monitoring
        appends detached features to ``s_values``.
        """
        x, _, _, _ = self.encoder(inputs)
        s = x.view(x.size(0), -1)

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        x_restored = self.decoder(x)
        hx = torch.Tensor([0])
        cx = torch.Tensor([0])
        value_intrinsic = self.critic_linear_intrinsic(s)
        return {
            'value': self.critic_linear(s),
            'action_logits': self.actor_linear(s),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': x_restored,
            'value_intrinsic': value_intrinsic,
            'kl': None,
            'memory_state': {},
        }


class A3CRules2378OracleFCIntrinsicCritic(A3CRules2378OracleFC):
    """Add an intrinsic value head to the FC-based oracle model."""
    def __init__(self, num_inputs, action_space, args):
        super(A3CRules2378OracleFCIntrinsicCritic, self).__init__(num_inputs, action_space, args)
        self.critic_linear_intrinsic = nn.Linear(self.hidden_size, 1)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.critic_linear_intrinsic.weight)
        std = 1.0 / math.sqrt(fan_in)
        nn.init.normal_(self.critic_linear_intrinsic.weight, mean=0.0, std=std)
        self.critic_linear_intrinsic.bias.data.fill_(0)
        self.critic_linear_intrinsic.weight.data.mul_(1.0)

    def forward(self, inputs, hx, cx, memory_state=None):
        """Return named policy/value outputs for batched observations.

        ``hx`` and ``cx`` are compatibility inputs; this model returns dummy
        recurrent tensors and an empty ``memory_state``. Optional monitoring
        appends detached features to ``s_values``.
        """
        x, _, _, _ = self.encoder(inputs)
        s = x.view(x.size(0), -1)

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])
        x = F.relu(self.fc(s))
        x_restored = self.decoder(x)
        value_intrinsic = self.critic_linear_intrinsic(x)
        return {
            'value': self.critic_linear(x),
            'action_logits': self.actor_linear(x),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': x_restored,
            'value_intrinsic': value_intrinsic,
            'kl': None,
            'memory_state': {},
        }


class A3CRules2378OracleNoSplitEncoders(nn.Module):
    """Share an encoder across policy, value and oracle branches.

    Args:
        num_inputs: Observation channel count for the shared encoder.
        action_space: Discrete action space; heads use action_space.n.
        args: Configuration including RMSNorm and diagnostic monitoring.
            Mixins additionally read actor/critic routing modes and memory decay.

    For 80x80 observations, shared features have shape [B, 64, 4, 4].
    Heads flatten their routed actor/critic maps; without split encoders,
    concatenated modes retain 128 channels (2048 flattened features).
    Policy logits have shape [B, action_space.n], values [B, 1]. The decoder
    reads actor features, unless a subclass replaces or removes the oracle.

    Forward returns a mapping rather than positional extras. The common
    value_intrinsic/oracle1_prediction entries can be None; FutureShared
    adds a detached shared_state target. Recurrent routing consumes explicit
    caller state and returns the next state without in-place modification.
    The bare shared-only model returns empty history.
    """
    def __init__(self, num_inputs, action_space, args):
        super().__init__()
        self.monitor_s = getattr(args, 'monitor_s', False)
        if self.monitor_s:
            self.s_values = []

        use_rmsnorm = getattr(args, 'use_rmsnorm', False)
        self.shared_encoder = EncoderRules234(num_inputs, latent_dim_conv=64, use_rmsnorm=use_rmsnorm)

        actor_ch = self._actor_branch_channels()
        critic_ch = self._critic_branch_channels()

        # Decoder restores from the actor/oracle branch features (actor_ch channels, 4x4).
        self.decoder = self._build_oracle_decoder(num_inputs, actor_ch)

        num_outputs = action_space.n
        self.actor_linear = nn.Linear(actor_ch * 16, num_outputs)
        self.critic_linear = nn.Linear(critic_ch * 16, 1)
        self._init_heads()
        self.train()

    def _build_oracle_decoder(self, num_inputs, actor_ch):
        return DecoderRules234(num_inputs, use_rmsnorm=False, latent_dim=actor_ch)

    # --- dim hooks: _SplitEncodersMixin overrides these to 64 (its conv output width) ---
    def _actor_branch_channels(self):
        return self._mode_channels(getattr(self, 'actor_input_mode', 'shared'))

    def _critic_branch_channels(self):
        return self._mode_channels(getattr(self, 'critic_input_mode', 'shared'))

    @staticmethod
    def _mode_channels(mode):
        return 128 if mode in ('concat', 'concat_memdiff', 'concat_memdiff_raw') else 64

    def _init_heads(self):
        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)
        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

    @staticmethod
    def _init_branch_conv(conv):
        if conv.bias is not None:
            conv.bias.data.fill_(0)
        gain = nn.init.calculate_gain('relu')
        fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(conv.weight)
        fan = (fan_in + fan_out) / 2
        std = gain / math.sqrt(fan)
        bound = math.sqrt(3.0) * std
        nn.init.uniform_(conv.weight, -bound, bound)

    # --- routing / encoding hooks (overridable by mixins) ---
    def _branch_inputs(self, shared, memory_state):
        """Inputs for the (actor/oracle, critic) branches. Base feeds current shared to both;
        _SharedFeatureDiffMixin overrides with diff/concat routing."""
        return shared, shared, {}

    def _encode_actor(self, x):
        """Base (no split): identity. _SplitEncodersMixin overrides with relu(conv)."""
        return x

    def _encode_critic(self, x):
        return x

    def _extra_outputs(self, actor_flat, shared):
        """Return extra named heads; intrinsic variants add value_intrinsic."""
        return {}

    def _oracle_output(self, actor_feat):
        return self.decoder(actor_feat)

    def _forward_core(self, inputs, memory_state):
        shared, _, _, _ = self.shared_encoder(inputs)
        shared = shared.view(shared.size(0), 64, 4, 4)

        actor_in, critic_in, next_state = self._branch_inputs(shared, memory_state)

        actor_feat = self._encode_actor(actor_in)
        critic_feat = self._encode_critic(critic_in)

        actor_flat = actor_feat.reshape(actor_feat.size(0), -1)
        critic_flat = critic_feat.reshape(critic_feat.size(0), -1)

        if self.monitor_s:
            self.s_values.append(shared.detach().cpu())

        x_restored = self._oracle_output(actor_feat)
        return actor_flat, critic_flat, x_restored, shared, next_state

    def forward(self, inputs, hx, cx, memory_state=None):
        """Return named heads and the next explicit recurrent state.

        Inputs are batched observations plus compatibility ``hx``/``cx``.
        ``memory_state`` is optional caller-owned history; it is not mutated
        or detached. The returned mapping carries policy/value/oracle heads,
        optional intrinsic/shared targets, and a fresh state dictionary.
        Monitoring may append detached features to ``s_values``.
        """
        actor_flat, critic_flat, x_restored, shared, next_state = self._forward_core(inputs, memory_state)
        hx = torch.Tensor([0])
        cx = torch.Tensor([0])
        return {
            'value': self.critic_linear(critic_flat),
            'action_logits': self.actor_linear(actor_flat),
            'hx': hx,
            'cx': cx,
            'oracle1_prediction': x_restored,
            'value_intrinsic': None,
            'kl': None,
            'memory_state': next_state,
            **self._extra_outputs(actor_flat, shared),
        }


class _SplitEncodersMixin:
    """Add separate actor/oracle and critic convolutional branches.

    Place this mixin before the no-split base and after the temporal-routing
    mixin so configured input widths are available during construction.
    """
    def __init__(self, num_inputs, action_space, args):
        super().__init__(num_inputs, action_space, args)
        actor_in = self._mode_channels(getattr(self, 'actor_input_mode', 'shared'))
        critic_in = self._mode_channels(getattr(self, 'critic_input_mode', 'shared'))
        self.actor_oracle_encoder = nn.Conv2d(actor_in, 64, kernel_size=3, stride=1, padding=1)
        self.critic_encoder = nn.Conv2d(critic_in, 64, kernel_size=3, stride=1, padding=1)
        self._init_branch_conv(self.actor_oracle_encoder)
        self._init_branch_conv(self.critic_encoder)

    # branch convs output 64 ch -> heads/decoder are sized at 64 regardless of input mode
    def _actor_branch_channels(self):
        return 64

    def _critic_branch_channels(self):
        return 64

    def _encode_actor(self, x):
        return F.relu(self.actor_oracle_encoder(x))

    def _encode_critic(self, x):
        return F.relu(self.critic_encoder(x))


class _IntrinsicCriticMixin:
    """Add ``value_intrinsic`` to the named forward output mapping.

    The intrinsic head reads actor/oracle features. This mixin also marks
    the capability used by Agent and loss code; its width follows routing.
    """
    def __init__(self, num_inputs, action_space, args):
        super().__init__(num_inputs, action_space, args)
        self.critic_linear_intrinsic = nn.Linear(self._actor_branch_channels() * 16, 1)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.critic_linear_intrinsic.weight)
        std = 1.0 / math.sqrt(fan_in)
        nn.init.normal_(self.critic_linear_intrinsic.weight, mean=0.0, std=std)
        self.critic_linear_intrinsic.bias.data.fill_(0)
        self.critic_linear_intrinsic.weight.data.mul_(1.0)

    def _extra_outputs(self, actor_flat, shared):
        return {'value_intrinsic': self.critic_linear_intrinsic(actor_flat)}


class _SharedFeatureDiffMixin:
    """Route actor and critic features using explicit temporal history.

    ``shared`` uses the current map; ``diff`` subtracts prev_shared;
    ``concat`` concatenates both along channels. ``concat_memdiff`` instead
    concatenates shared with its normalized discounted-history difference;
    ``concat_memdiff_raw`` uses the unnormalized difference. A first
    observation has zero temporal difference. Each branch selects its mode
    independently; defaults are actor=concat and critic=shared.

    The five fields are prev_shared, memdiff_sum, memdiff_count, memdiff_w
    and memdiff_w_prev. Tensor history retains gradients across real steps.
    A forward returns a new dictionary and never commits it to the model;
    Agent commits once per observation, resets after episode targets are
    recorded, and detaches tensor fields after each optimizer update.
    Auxiliary bootstrap/probe calls can reuse history without advancing it
    by discarding returned state. Modes are set before head construction so
    channel widths agree with the selected inputs.
    """
    _VALID_MODES = ('shared', 'diff', 'concat', 'concat_memdiff', 'concat_memdiff_raw')

    def __init__(self, num_inputs, action_space, args):
        self.actor_input_mode = getattr(args, 'actor_input_mode', 'concat')
        self.critic_input_mode = getattr(args, 'critic_input_mode', 'shared')
        self.gamma_memory = getattr(args, 'gamma_memory', 0.99)
        assert self.actor_input_mode in self._VALID_MODES, f"bad actor_input_mode: {self.actor_input_mode}"
        assert self.critic_input_mode in self._VALID_MODES, f"bad critic_input_mode: {self.critic_input_mode}"
        super().__init__(num_inputs, action_space, args)

    def _memory_diffs(self, shared, memory_state):
        """Return normalized/raw differences and updated history without mutation."""
        next_state = {
            'prev_shared': None, 'memdiff_sum': None, 'memdiff_count': 0,
            'memdiff_w': 0.0, 'memdiff_w_prev': 1.0,
            **(memory_state or {}),
        }
        (normalized, raw, total, count, weight, previous_weight) = _feature_memory_diffs(
            shared, self.gamma_memory, next_state.get('memdiff_sum'),
            next_state.get('memdiff_count', 0), next_state.get('memdiff_w', 0.0),
            next_state.get('memdiff_w_prev', 1.0),
        )
        next_state.update(memdiff_sum=total, memdiff_count=count,
                          memdiff_w=weight, memdiff_w_prev=previous_weight)
        return normalized, raw, next_state

    def _branch_inputs(self, shared, memory_state):
        """Return routed actor/critic inputs and a fresh five-field state."""
        next_state = {
            'prev_shared': None, 'memdiff_sum': None, 'memdiff_count': 0,
            'memdiff_w': 0.0, 'memdiff_w_prev': 1.0,
            **(memory_state or {}),
        }
        prev = next_state.get('prev_shared')
        diff = torch.zeros_like(shared) if prev is None else shared - prev
        # Keep the graph here; the Agent detaches only after a rollout update.
        next_state['prev_shared'] = shared
        memory_modes = (self.actor_input_mode, self.critic_input_mode)
        normalized_memdiff = raw_memdiff = None
        if 'concat_memdiff' in memory_modes or 'concat_memdiff_raw' in memory_modes:
            normalized_memdiff, raw_memdiff, next_state = self._memory_diffs(shared, next_state)
        pick = {
            'shared': shared,
            'diff': diff,
            'concat': torch.cat([shared, diff], dim=1),
            'concat_memdiff': (
                torch.cat([shared, normalized_memdiff], dim=1)
                if normalized_memdiff is not None else None
            ),
            'concat_memdiff_raw': (
                torch.cat([shared, raw_memdiff], dim=1)
                if raw_memdiff is not None else None
            ),
        }
        return pick[self.actor_input_mode], pick[self.critic_input_mode], next_state


# --- Split-encoder variants (classic topology: per-branch conv encoders). Names/configs unchanged. ---
class _FutureSharedDiffTargetMixin:
    """Predict a future shared-feature change instead of reconstructing pixels.

    Expose detached ``shared_state`` targets alongside trainable oracle
    predictions. Terminal target encoding does not advance recurrent state.
    """
    predicts_shared_diff = True

    def __init__(self, num_inputs, action_space, args):
        super().__init__(num_inputs, action_space, args)
        self.shared_future_delta_head = nn.Conv2d(
            self._actor_branch_channels(), 64, kernel_size=1
        )
        self._init_branch_conv(self.shared_future_delta_head)
    def _oracle_output(self, actor_feat):
        return self.shared_future_delta_head(actor_feat)

    def _extra_outputs(self, actor_flat, shared):
        return {**super()._extra_outputs(actor_flat, shared), 'shared_state': shared.detach()}

    def terminal_next_shared(self, next_batched_input):
        """Encode a detached terminal target without advancing temporal history."""
        with torch.no_grad():
            next_shared, _, _, _ = self.shared_encoder(next_batched_input)
        return next_shared.view(next_shared.size(0), 64, 4, 4).detach()


class A3CRules2378OracleSplitEncoders(_SplitEncodersMixin, A3CRules2378OracleNoSplitEncoders):
    """Add separate actor/oracle and critic encoders to the oracle model."""
    pass


class A3CRules2378OracleSplitEncodersIntrinsicCritic(_IntrinsicCriticMixin, A3CRules2378OracleSplitEncoders):
    """Add an intrinsic value head to the split-encoder oracle model."""
    pass


class A3CRules2378OracleSplitEncodersSharedDiff(_SharedFeatureDiffMixin, A3CRules2378OracleSplitEncoders):
    """Combine temporal routing with separate convolutional branches."""
    pass


class A3CRules2378OracleSplitEncodersSharedDiffIntrinsicCritic(_SharedFeatureDiffMixin, _IntrinsicCriticMixin, A3CRules2378OracleSplitEncoders):
    """Combine temporal routing, split encoders and an intrinsic value head."""
    pass


# --- No-split variants (heads read shared/diff/concat directly; no per-branch conv). ---
class A3CRules2378NoOracleNoSplitShared(A3CRules2378OracleNoSplitEncoders):
    """Use shared features for policy and external value without an oracle."""
    def _build_oracle_decoder(self, num_inputs, actor_ch):
        return None

    def _oracle_output(self, actor_feat):
        return None


class A3CRules2378NoOracleNoSplitSharedDiff(
        _SharedFeatureDiffMixin, A3CRules2378NoOracleNoSplitShared):
    """Add temporal feature routing to the direct external-critic model."""
    pass


class A3CRules2378OracleNoSplitSharedDiff(_SharedFeatureDiffMixin, A3CRules2378OracleNoSplitEncoders):
    """Route shared and temporal features directly to oracle model heads."""
    pass


class A3CRules2378OracleNoSplitSharedDiffIntrinsicCritic(_SharedFeatureDiffMixin, _IntrinsicCriticMixin, A3CRules2378OracleNoSplitEncoders):
    """Add an intrinsic value head to the no-split temporal oracle model."""
    pass


class A3CRules2378OracleNoSplitSharedFutureDiff(
        _FutureSharedDiffTargetMixin, _SharedFeatureDiffMixin,
        A3CRules2378OracleNoSplitEncoders):
    """Predict future shared-feature changes with temporal input routing."""
    pass


class A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic(
        _FutureSharedDiffTargetMixin, _SharedFeatureDiffMixin, _IntrinsicCriticMixin,
        A3CRules2378OracleNoSplitEncoders):
    """Combine future shared-feature prediction with an intrinsic value head."""
    pass
