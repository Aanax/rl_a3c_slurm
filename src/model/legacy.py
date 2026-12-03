"""Legacy tuple-output hierarchies with their original memory behavior.

These classes remain separate from the named-output/Agent-owned-history
interface. For standard inputs they form 64-channel first-level features
and sample a 16-way second-level action internally. The eight-element
return is value1, logits1, hx, cx, None, None, value2, logits2.

The two memory variants maintain detached running_mem and prev_x_conv
inside the model; they do not accept the supported explicit memory_state
API. Existing sampling, diagnostic output and reset limitations are
preserved. Documentation does not imply that the separate legacy Agent
path has been repaired or given the supported hierarchy semantics.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


from .common import EncoderRules234, EncoderRules234_2, EncoderRules234_2_mem


class Hierarchial(nn.Module):
    """Implement the legacy sampled two-level hierarchy with eight outputs.

    Unlike supported dictionary models, this class retains its tuple API
    and samples a level-two action inside forward.
    """
    def __init__(self, num_inputs, action_space, args):
        super(Hierarchial, self).__init__()
        self.hidden_size = args.hidden_size
        self.monitor_s = getattr(args, 'monitor_s', False)
        if self.monitor_s:
            self.s_values = []

        num_outputs = action_space.n

        # Level 1 encoder (same as A3CRules2378)
        use_rmsnorm = getattr(args, 'use_rmsnorm', False)
        self.level1_encoder = EncoderRules234(num_inputs, latent_dim_conv=64, use_rmsnorm=use_rmsnorm)

        # Level 2 encoder (64*4*4 input)
        self.level2_encoder = EncoderRules234_2()

        # Level 2 heads (32*4*4 = 512 input)
        self.critic_linear2 = nn.Linear(32*4*4, 1)
        self.actor_linear2 = nn.Linear(32*4*4, 16)

        # Level 1 heads (64*4*4 = 1024 input, concat with a2)
        self.critic_linear = nn.Linear(64*4*4, 1)
        self.actor_linear = nn.Linear(64*4*4 + 16, num_outputs)

        # Initialize level 2 heads
        for linear in [self.critic_linear2, self.actor_linear2]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        # Initialize level 1 heads
        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

        self.train()

    def forward(self, inputs, hx, cx, mem=None):
        """Return legacy (value1, logits1, hx, cx, None, None, value2, logits2).

        ``inputs`` is a batch of observations; ``hx``, ``cx`` and ``mem`` are
        compatibility inputs. Forward samples the option and can record
        monitoring features. Memory variants also update their detached
        model-owned feature history.
        """
        # Level 1 encoding
        s, _, _, _ = self.level1_encoder(inputs)  # s: 64*4*4

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])

        # Level 2 processing
        s2 = s #F.relu(s)
        s2, _, _, _ = self.level2_encoder(s2)  # s2: 32*4*4
        s2_flat = s2.view(s2.size(0), -1)
        a2_logits = self.actor_linear2(s2_flat)
        V2 = self.critic_linear2(s2_flat)

        # Sample from a2 probabilities to get one-hot binary vector
        a2_probs = F.softmax(a2_logits, dim=1)
        a2_sample = a2_probs.multinomial(1)  # Sample
        a2_onehot = torch.zeros_like(a2_probs)
        a2_onehot.scatter_(1, a2_sample, 1.0)  # Create binary

        # Level 1 processing
        s_flat = s.view(s.size(0), -1)
        s_flat = F.relu(s_flat)
        actor_input = torch.cat([s_flat, a2_onehot], dim=1)
        a1 = self.actor_linear(actor_input)
        V1 = self.critic_linear(s_flat)

        return V1, a1, hx, cx, None, None, V2, a2_logits


class Hierarchial_memory(nn.Module):
    """Add model-owned, detached feature memory to the legacy hierarchy.

    Forward updates ``running_mem`` and ``prev_x_conv`` and returns the
    legacy eight-element tuple. This path does not use Agent-owned state.
    """
    def __init__(self, num_inputs, action_space, args):
        super(Hierarchial_memory, self).__init__()
        self.hidden_size = args.hidden_size
        self.gamma1 = args.gamma
        self.monitor_s = getattr(args, 'monitor_s', False)
        if self.monitor_s:
            self.s_values = []

        num_outputs = action_space.n

        # Level 1 encoder (same as A3CRules2378)
        use_rmsnorm = getattr(args, 'use_rmsnorm', False)
        self.level1_encoder = EncoderRules234(num_inputs, latent_dim_conv=64, use_rmsnorm=use_rmsnorm)

        # Level 2 encoder (64*4*4 input)
        self.level2_encoder = EncoderRules234_2_mem()

        # Level 2 heads (32*4*4 = 512 input)
        self.critic_linear2 = nn.Linear((32+32)*4*4, 1)
        self.actor_linear2 = nn.Linear((32+32)*4*4, 16)

        # Level 1 heads (64*4*4 = 1024 input + 1024 memory)
        self.critic_linear = nn.Linear(1024 + 1024, 1)
        self.actor_linear = nn.Linear(64*4*4 + 16, num_outputs)

        # Initialize level 2 heads
        for linear in [self.critic_linear2, self.actor_linear2]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        # Initialize level 1 heads
        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

        # Internal memory for running differences on features (level1 only)
        self.running_mem = torch.zeros((1,64,4,4))
        self.prev_x_conv = torch.zeros((1,64,4,4))

        self.train()

    def forward(self, inputs, hx, cx, mem=None):
        """Return legacy (value1, logits1, hx, cx, None, None, value2, logits2).

        ``inputs`` is a batch of observations; ``hx``, ``cx`` and ``mem`` are
        compatibility inputs. Forward samples the option and can record
        monitoring features. Memory variants also update their detached
        model-owned feature history.
        """
        # Level 1 encoding
        s, _, _, _ = self.level1_encoder(inputs)  # s: 64*4*4

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])

        x_conv = s  # Keep as 4D tensor (64,4,4)

        # Compute running mem (level1 only)
        if self.running_mem is None:
            self.running_mem = torch.zeros_like(x_conv)
        if self.prev_x_conv is not None:
            diff = (x_conv - self.prev_x_conv).detach()
            self.running_mem = (diff + self.gamma1 * self.running_mem).detach()

        self.prev_x_conv = x_conv.detach()

        # Level 2
        # Level 2 processing with memory
        s2 = s#F.relu(s)
        # Concat s2 with relu(running memory) along channel dimension
        #F.relu(self.running_mem)
        s2_input = torch.cat([s2, self.running_mem], dim=1) # 64 + 64 at input
        s2, _, _, _ = self.level2_encoder(s2_input)  # s2: (32+32)*4*4 = 64*4*4
        s2_flat = s2.view(s2.size(0), -1)
        a2_logits = self.actor_linear2(s2_flat)
        V2 = self.critic_linear2(s2_flat)

        # Sample from a2 probabilities to get one-hot binary vector
        a2_probs = F.softmax(a2_logits, dim=1)
        a2_sample = a2_probs.multinomial(1)  # Sample
        a2_onehot = torch.zeros_like(a2_probs)
        a2_onehot.scatter_(1, a2_sample, 1.0)  # Create binary


        # Level 1 processing
        # Flatten features for linear layers but keep memory as 4D
        s_flat = x_conv.view(x_conv.size(0), -1)
        critic_input = torch.cat([s_flat, self.running_mem.view(self.running_mem.size(0), -1)], dim=1)
        V1 = self.critic_linear(critic_input)
        actor_input = torch.cat([s_flat, a2_onehot], dim=1)
        a1 = self.actor_linear(actor_input)

        return V1, a1, hx, cx, None, None, V2, a2_logits


class Hierarchial_memory_memrelu(nn.Module):
    """Apply ReLU to memory copies used by the legacy hierarchy.

    Memory remains model-owned and detached; forward preserves the legacy
    eight-element tuple contract.
    """
    def __init__(self, num_inputs, action_space, args):
        super(Hierarchial_memory_memrelu, self).__init__()
        self.hidden_size = args.hidden_size
        self.gamma1 = args.gamma
        self.monitor_s = getattr(args, 'monitor_s', False)
        if self.monitor_s:
            self.s_values = []

        num_outputs = action_space.n

        # Level 1 encoder (same as A3CRules2378)
        use_rmsnorm = getattr(args, 'use_rmsnorm', False)
        self.level1_encoder = EncoderRules234(num_inputs, latent_dim_conv=64, use_rmsnorm=use_rmsnorm)

        # Level 2 encoder (64*4*4 input)
        self.level2_encoder = EncoderRules234_2_mem()

        # Level 2 heads ((32+32)*4*4 = 512 input)
        self.critic_linear2 = nn.Linear((32+32)*4*4, 1)
        self.actor_linear2 = nn.Linear((32+32)*4*4, 16)

        # Level 1 heads (64*4*4 = 1024 input + 1024 memory)
        self.critic_linear = nn.Linear(1024 + 1024, 1)
        self.actor_linear = nn.Linear(64*4*4 + 16, num_outputs)

        # Initialize level 2 heads
        for linear in [self.critic_linear2, self.actor_linear2]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        # Initialize level 1 heads
        for linear in [self.critic_linear, self.actor_linear]:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
            std = 1.0 / math.sqrt(fan_in)
            nn.init.normal_(linear.weight, mean=0.0, std=std)
            linear.bias.data.fill_(0)

        self.actor_linear.weight.data.mul_(0.01)
        self.critic_linear.weight.data.mul_(1.0)

        # Internal memory for running differences on features (level1 only)
        self.running_mem = torch.zeros((1,64,4,4))
        self.prev_x_conv = torch.zeros((1,64,4,4))

        self.train()

    def forward(self, inputs, hx, cx, mem=None):
        """Return legacy (value1, logits1, hx, cx, None, None, value2, logits2).

        ``inputs`` is a batch of observations; ``hx``, ``cx`` and ``mem`` are
        compatibility inputs. Forward samples the option and can record
        monitoring features. Memory variants also update their detached
        model-owned feature history.
        """
        # Level 1 encoding
        s, _, _, _ = self.level1_encoder(inputs)  # s: 64*4*4

        if self.monitor_s:
            self.s_values.append(s.detach().cpu())

        hx = torch.Tensor([0])
        cx = torch.Tensor([0])

        x_conv = s  # Keep as 4D tensor (64,4,4)

        # Compute running mem (level1 only)
        if self.running_mem is None:
            self.running_mem = torch.zeros_like(x_conv)
        if self.prev_x_conv is not None:
            diff = (x_conv - self.prev_x_conv).detach()
            self.running_mem = (diff + self.gamma1 * self.running_mem).detach()

        self.prev_x_conv = x_conv.detach()

        # Create copies of memory and pass through ReLU
        mem_for_level2 = F.relu(self.running_mem.clone())
        mem_for_critic = F.relu(self.running_mem.clone())

        # Level 2 processing with memory copy through ReLU
        s2 = s
        s2_input = torch.cat([s2, mem_for_level2], dim=1)  # 64 + 64 at input
        s2, _, _, _ = self.level2_encoder(s2_input)  # s2: (32+32)*4*4 = 64*4*4
        s2_flat = s2.view(s2.size(0), -1)
        a2_logits = self.actor_linear2(s2_flat)
        V2 = self.critic_linear2(s2_flat)

        # Sample from a2 probabilities to get one-hot binary vector
        a2_probs = F.softmax(a2_logits, dim=1)
        a2_sample = a2_probs.multinomial(1)  # Sample
        a2_onehot = torch.zeros_like(a2_probs)
        a2_onehot.scatter_(1, a2_sample, 1.0)  # Create binary

        # Level 1 processing
        # Flatten features for linear layers
        s_flat = x_conv.view(x_conv.size(0), -1)
        # Use memory copy through ReLU for critic
        critic_input = torch.cat([s_flat, mem_for_critic.view(mem_for_critic.size(0), -1)], dim=1)
        V1 = self.critic_linear(critic_input)
        actor_input = torch.cat([s_flat, a2_onehot], dim=1)
        a1 = self.actor_linear(actor_input)

        return V1, a1, hx, cx, None, None, V2, a2_logits
