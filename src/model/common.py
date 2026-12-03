"""Shared encoders, decoders and pure temporal-feature calculations.

The standard Atari path maps [B, channels, 80, 80] observations to
64-channel 4x4 features. Level-two encoders preserve spatial resolution
while projecting channel counts. Encoders retain four-element compatibility
returns: feature tensor followed by three None fields. Decoders return a
trainable observation prediction; this module does not calculate losses.

Temporal history calculations accept tensors/scalars explicitly and return
new history fields. They preserve graphs; callers decide when to commit,
reset and detach state. No Agent or optimizer dependency is introduced.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RMSNorm(nn.Module):
    """Normalize the last feature dimension by its root mean square."""
    def __init__(self, d, p=-1., eps=1e-8, bias=False):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.d = d
        self.p = p
        self.bias = bias
        self.scale = nn.Parameter(torch.ones(d))
        if self.bias:
            self.offset = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        """Normalize ``x`` while preserving its shape and gradient graph."""
        if self.p < 0. or self.p > 1.:
            norm_x = x.norm(2, dim=-1, keepdim=True)
            d_x = self.d
        else:
            partial_size = int(self.d * self.p)
            partial_x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)
            norm_x = partial_x.norm(2, dim=-1, keepdim=True)
            d_x = partial_size
        rms_x = norm_x * d_x ** (-1. / 2)
        x_normed = x / (rms_x + self.eps)
        if self.bias:
            return self.scale * x_normed + self.offset
        return self.scale * x_normed


class EncoderRules234(nn.Module):
    """Encode observations with convolution, pooling and optional RMSNorm."""
    def __init__(self, num_inputs, latent_dim_conv=64, use_rmsnorm=False):
        super(EncoderRules234, self).__init__()
        self.use_rmsnorm = use_rmsnorm
        self.conv1 = nn.Conv2d(num_inputs, 32, 5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(32, 32, 5, stride=1, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 4, stride=1, padding=1)
        self.conv4 = nn.Conv2d(64, latent_dim_conv, 3, stride=1, padding=1)
        self.rmsnorm = RMSNorm((1024))
        self.reset_parameters()

    def reset_parameters(self):
        convs = [self.conv1, self.conv2, self.conv3, self.conv4]
        gain = nn.init.calculate_gain('relu')
        for conv in convs:
            if conv.bias is not None:
                conv.bias.data.fill_(0)
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(conv.weight)
            if conv is self.conv1:
                fan = fan_in
            else:
                fan = (fan_in + fan_out) / 2
            if fan > 0:
                std = gain / math.sqrt(fan)
                bound = math.sqrt(3.0) * std
                nn.init.uniform_(conv.weight, -bound, bound)

    def forward(self, x):
        """Return encoded features and three unused compatibility fields."""
        # Rule 2: 3 conv-relu-maxpool layers
        x = F.relu(F.max_pool2d(self.conv1(x), 2, 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2, 2))
        x = F.relu(F.max_pool2d(self.conv3(x), 2, 2))
        # Rule 3: conv4-relu-maxpool
        x = F.relu(F.max_pool2d(self.conv4(x), 2, 2))
        # Rule 4: RMS-norm (optional) - controlled by use_rmsnorm flag
        if self.use_rmsnorm:
            x = x.view(x.size(0), -1)
            x = self.rmsnorm(x)
        return x, None, None, None


class EncoderRules234_2(nn.Module):
    """Encode 64-channel shared features as 32-channel level-two features."""
    def __init__(self):
        super(EncoderRules234_2, self).__init__()
        self.conv1 = nn.Conv2d(64, 32, 3, stride=1, padding=1)
        self.reset_parameters()

    def reset_parameters(self):
        convs = [self.conv1]#, self.conv2, self.conv3, self.conv4]
        gain = nn.init.calculate_gain('relu')
        for conv in convs:
            if conv.bias is not None:
                conv.bias.data.fill_(0)
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(conv.weight)
            if conv is self.conv1:
                fan = fan_in
            else:
                fan = (fan_in + fan_out) / 2
            if fan > 0:
                std = gain / math.sqrt(fan)
                bound = math.sqrt(3.0) * std
                nn.init.uniform_(conv.weight, -bound, bound)

    def forward(self, x):
        """Return a 32-channel feature map and three compatibility fields."""
        # s1 dim 1024 at input? non flat!!! 64*4*4

        x = F.relu(self.conv1(x))
        return x, None, None, None

class EncoderRules234_2_mem(nn.Module):
    """Encode concatenated features and memory from 128 to 64 channels."""
    def __init__(self):
        super(EncoderRules234_2_mem, self).__init__()
        # Concatenated current features and memory share this projection.
        self.conv1 = nn.Conv2d(64+64, 32+32, 3, stride=1, padding=1)
        self.reset_parameters()

    def reset_parameters(self):
        convs = [self.conv1]
        gain = nn.init.calculate_gain('relu')
        for conv in convs:
            if conv.bias is not None:
                conv.bias.data.fill_(0)
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(conv.weight)
            if conv is self.conv1:
                fan = fan_in
            else:
                fan = (fan_in + fan_out) / 2
            if fan > 0:
                std = gain / math.sqrt(fan)
                bound = math.sqrt(3.0) * std
                nn.init.uniform_(conv.weight, -bound, bound)

    def forward(self, x):
        """Encode 128-channel input and print the resulting feature shape."""
        # s1 dim 1024 at input? non flat!!! 64*4*4

        x = F.relu(self.conv1(x))

        print(f"Final output shape: {x.shape}")
        return x, None, None, None

class DecoderRules234(nn.Module):
    """Decode convolutional features into an observation-shaped prediction."""
    def __init__(self, num_inputs, use_rmsnorm=False, latent_dim=64):
        super(DecoderRules234, self).__init__()
        self.use_rmsnorm = use_rmsnorm
        # Mirror of EncoderRules234 convolutions in reverse order.
        self.deconv4 = nn.ConvTranspose2d(latent_dim, 64, 3, stride=1, padding=1)
        self.deconv3 = nn.ConvTranspose2d(64, 32, 4, stride=1, padding=1)
        self.deconv2 = nn.ConvTranspose2d(32, 32, 5, stride=1, padding=1)
        self.deconv1 = nn.ConvTranspose2d(32, num_inputs, 5, stride=1, padding=2)

    def forward(self, x):
        """Decode a feature map or RMSNorm-flattened feature vector."""
        if self.use_rmsnorm and x.dim() == 2:
            spatial = int(math.sqrt(x.size(1) // 64))
            x = x.view(x.size(0), 64, spatial, spatial)
        # Undo max-pool stages with target spatial sizes for 80x80 inputs.
        x = F.interpolate(x, size=(9, 9), mode="nearest")
        x = F.relu(self.deconv4(x))
        x = F.interpolate(x, size=(18, 18), mode="nearest")
        x = F.relu(self.deconv3(x))
        x = F.interpolate(x, size=(38, 38), mode="nearest")
        x = F.relu(self.deconv2(x))
        x = F.interpolate(x, size=(80, 80), mode="nearest")
        x = self.deconv1(x)
        return x


class DecoderRules234FC(DecoderRules234):
    """Project fully connected features into the convolutional decoder."""
    def __init__(self, hidden_size, num_inputs):
        super(DecoderRules234FC, self).__init__(num_inputs, use_rmsnorm=False)
        self.fc = nn.Linear(hidden_size, 1024)

    def forward(self, x):
        """Project an FC vector and decode it into observation channels."""
        x = self.fc(x)
        x = x.view(x.size(0), 64, 4, 4)
        return super(DecoderRules234FC, self).forward(x)


def _feature_memory_diffs(shared, gamma, total, count, weight, previous_weight):
    """Return two feature differences and the next discounted history fields.

    Args:
        shared: Current feature tensor, matching the stored history shape.
        gamma: Memory decay, independent of reward/oracle-target discounts.
        total: Stored scaled feature sum, or None for empty history.
        count: Number of previously committed observations.
        weight: Accumulated history normalization weight.
        previous_weight: Scale used when storing the previous sum.

    For empty history, both differences are zero and total becomes shared.
    Otherwise corrected = total * previous_weight / weight; normalized is
    shared - corrected, and raw is
    shared - total * (1 - gamma) * previous_weight. The next stored sum is
    shared / weight + gamma * corrected. Weight then increases by gamma^count
    and count by one. This scaling is preserved exactly rather than replacing
    the recurrence with an unnormalized moving average.

    Returns:
        normalized, raw, next_sum, next_count, next_weight, next_previous_weight.
        No input tensor is mutated or detached. Even gamma=0 retains the
        previous feature graph until the Agent detaches a rollout boundary.
    """
    if total is None or count == 0:
        normalized = raw = torch.zeros_like(shared)
        total = shared
    else:
        # The stored sum is scaled by the previous history weight.
        raw = shared - total * ((1.0 - gamma) * previous_weight)
        corrected = total * (previous_weight / weight)
        normalized = shared - corrected
        total = shared / weight + gamma * corrected
        previous_weight = weight
    weight += gamma ** count
    return normalized, raw, total, count + 1, weight, previous_weight
