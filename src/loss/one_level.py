"""Single-level returns, policy advantages and oracle reconstruction losses.

The trainer prepares detached bootstrap tails and rollout buffers. Losses
sum over steps rather than averaging. This module builds graphs only; the
trainer performs backward, shared-gradient transfer and optimizer updates.
"""
import torch
import torch.nn.functional as F

import models as model


def compute_oracle_losses(args, player, R, R_intrinsic, w_intrinsic):
    """Compute one-level actor, critic and oracle terms from rollout buffers.

    Args:
        args: Discounts, advantage mode and loss coefficients. ``gamma``
            discounts rewards/GAE; ``gamma_oracle`` discounts oracle targets.
        player: Ordered rollout buffers. Values/log probabilities retain
            graphs; observations/shared feature targets are detached.
        R: External bootstrap value after the last rollout step.
        R_intrinsic: Corresponding intrinsic bootstrap value.
        w_intrinsic: Enables intrinsic contributions to policy advantage.

    The reverse external return is R = gamma * R + reward. Each value term
    is 0.5 * (R - V)^2. ``advantage`` mode uses detached return advantages;
    ``td`` mode accumulates TD residuals with gamma * tau. The actor uses
    the sum of external and enabled intrinsic advantages, optionally divided
    by detached action probability plus the configured correction epsilon.

    When the oracle loss is enabled, its target obeys
    G = gamma_oracle * G + next_state - state. FutureShared models instead
    use detached shared-feature differences. The initial G is a clone of the
    last prediction. Targets are detached before cosine comparison. Detached
    cosine similarity gives intrinsic reward (1 - gamma) * cosine; a second
    reverse return trains the intrinsic value. The oracle prediction keeps
    gradients in -cosine(prediction, target) * detached_external_delta, scaled
    by w_restoration_loss. Its target/reward paths do not train the decoder.

    Returns:
        Policy, external value, intrinsic value and restoration loss sums,
        then Python cosine diagnostics in reverse traversal order. Neither
        backward nor parameter updates are performed.
    """
    policy_loss = 0
    value_loss = 0
    value_intrinsic_loss = 0
    restoration_loss = 0
    cosine_const_values = []
    gae = torch.zeros_like(R)
    gae_intrinsic = torch.zeros_like(R_intrinsic)

    if args.w_restoration_loss > 0 and len(player.x_restoreds) > 0:
        G_t = player.x_restoreds[-1].clone()
    for i in reversed(range(len(player.rewards))):
        R = args.gamma * R + player.rewards[i]
        advantage = R - player.values[i]
        value_loss = value_loss + 0.5 * advantage.pow(2)

        if args.delta_t_mode == 'advantage':
            delta_t = advantage.detach()
        else:
            delta_t = (
                player.rewards[i]
                + args.gamma * player.values[i + 1].data
                - player.values[i].data
            )

        if args.w_restoration_loss > 0 and len(player.x_restoreds) > 0:
            if isinstance(player.model, model._FutureSharedDiffTargetMixin):
                if len(player.shared_states) != len(player.rewards) + 1:
                    raise ValueError('shared feature transitions are misaligned')
                G_t = (G_t * args.gamma_oracle
                       + player.shared_states[i + 1] - player.shared_states[i])
            else:
                G_t = G_t * args.gamma_oracle + player.next_states[i] - player.states[i]

            if getattr(player.model, 'predicts_shared_diff', False):
                G_const = G_t.detach().view(-1)
            elif args.relu_g_const:
                G_const = F.relu(G_t.detach().view(-1))
            else:
                G_const = G_t.detach().view(-1)

            # Reward cosine is detached; only the restoration term trains the oracle.
            cosine_const = F.cosine_similarity(
                player.x_restoreds[i].detach().view(-1),
                G_const,
                dim=0
            ).squeeze(0)
            cosine_const_values.append(cosine_const.item())
            oracle_r = (1.0 - args.gamma) * cosine_const

            R_intrinsic = args.gamma * R_intrinsic + oracle_r
            intrinsic_advantage = R_intrinsic - player.values_intrinsic[i]
            value_intrinsic_loss = value_intrinsic_loss + 0.5 * intrinsic_advantage.pow(2)

            if args.delta_t_mode == 'advantage':
                delta_t_intrinsic = intrinsic_advantage.detach() * w_intrinsic
            else:
                delta_t_intrinsic = (
                    oracle_r
                    + args.gamma * player.values_intrinsic[i + 1].data
                    - player.values_intrinsic[i].data
                ) * w_intrinsic

            cosine_restoreds = -F.cosine_similarity(
                player.x_restoreds[i].view(-1),
                G_const,
                dim=0,
            )
            restoration_loss = restoration_loss + args.w_restoration_loss * cosine_restoreds * delta_t
        else:
            delta_t_intrinsic = 0.0

        if args.delta_t_mode == 'advantage':
            gae = delta_t
            gae_intrinsic = delta_t_intrinsic
        else:
            gae = gae * args.gamma * args.tau + delta_t
            gae_intrinsic = gae_intrinsic * args.gamma * args.tau + delta_t_intrinsic
        policy_advantage = gae + gae_intrinsic
        if args.empirical_distribution_correction:
            policy_advantage = policy_advantage / (player.log_probs[i].detach().exp() + args.empirical_distribution_correction_epsilon)
        policy_loss = (
            policy_loss
            - (player.log_probs[i] * policy_advantage)
            - (args.entropy_coef * player.entropies[i])
        )

    return (
        policy_loss,
        value_loss,
        value_intrinsic_loss,
        restoration_loss,
        cosine_const_values,
    )


def compute_losses(args, player, R, R_intrinsic, w_intrinsic):
    """Combine one-level loss sums and optional weighted KL terms.

    The arguments follow ``compute_oracle_losses``. For every available KL
    buffer entry, add w_kld_loss * KL when its coefficient is positive. The
    optimizer objective is policy + 0.5 * external_value + KL + restoration
    + 0.5 * intrinsic_value * w_intrinsic. Value sums already contain their
    per-step factor 0.5; this outer weighting is intentionally additional.

    Returns:
        (total, policy, external_value, intrinsic_value, restoration, KL,
        cosine_diagnostics). These are rollout sums, not means. The trainer
        logs half-scaled value sums separately; intrinsic logging does not
        apply w_intrinsic even though the optimizer objective does. Tensor
        gradients remain attached until the caller executes backward.
    """
    (
        policy_loss,
        value_loss,
        value_intrinsic_loss,
        restoration_loss,
        cosine_const_values,
    ) = compute_oracle_losses(args, player, R, R_intrinsic, w_intrinsic)

    # Additional losses for VAE models (only compute if weights > 0)
    kld_loss = 0
    if args.w_kld_loss > 0:
        for i in range(len(player.rewards)):
            if args.w_kld_loss > 0 and len(player.kls) > i:
                kld_loss += args.w_kld_loss * player.kls[i]

    total_loss = policy_loss + 0.5 * value_loss + kld_loss + restoration_loss + 0.5 * value_intrinsic_loss * w_intrinsic

    return (total_loss, policy_loss, value_loss, value_intrinsic_loss, restoration_loss, kld_loss, cosine_const_values)
