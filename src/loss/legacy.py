"""Preserved legacy hierarchical returns and the generic fallback objective.

Legacy v1/v2 use a different actor/critic target construction from the
current oracle hierarchy. Their numerical distinctions remain explicit;
this module does not reinterpret them as the TwoLevel algorithm.
"""
import torch
from .one_level import compute_oracle_losses


def compute_level2_loss_v1(args, player, i, gae2, R2):
    """Compute legacy v1 second-level value and GAE terms for one step.

    The critic reward is detached V1[i] * (1 - gamma), then
    R2 = gamma2 * R2 + reward. Value loss is 0.5 * (R2 - V2[i])^2.
    The separate TD residual bootstraps detached V2[i+1] and updates gae2
    with gamma2 * tau. Returns the advantage, value term, residual, updated
    GAE and updated R2; the caller continues backward through the rollout.
    """
    # r2_i = V1_i (r for critic2 is V1)
    r2_i = player.values[i].detach() * (1 - args.gamma)
    R2 = args.gamma2 * R2 + r2_i
    advantage2 = R2 - player.values2[i]
    value_loss2_i = 0.5 * advantage2.pow(2)

    # Generalized Advantage Estimation for level 2
    delta_t2 = (
        r2_i
        + args.gamma2 * player.values2[i + 1].data
        - player.values2[i].data
    )

    gae2 = gae2 * args.gamma2 * args.tau + delta_t2

    return advantage2, value_loss2_i, delta_t2, gae2, R2


def compute_level2_loss_v2(args, player, i, r2, V2Target, gae2):
    """Compute legacy v2 smoothed-reward target and second-level GAE.

    First update r2 = gamma * r2 + (1 - gamma) * environment_reward, then
    V2Target = gamma2 * V2Target + r2. The value advantage detaches that
    target before subtracting V2[i]. GAE deliberately still uses the v1
    reward detached V1[i] * (1 - gamma), not the smoothed environment reward.
    Returns advantage, value term, TD residual, GAE, r2 and V2Target.
    """
    # r2 = g1 * r2 + (1 - g1) * r[i]
    r2 = args.gamma * r2 + (1 - args.gamma) * player.rewards[i]
    # V2Target := V2Target * g2 + r2
    V2Target = V2Target * args.gamma2 + r2
    # a2 = V2Target.detach - V2[i]
    advantage2 = V2Target.detach() - player.values2[i]
    value_loss2_i = 0.5 * advantage2.pow(2)

    # Use V1(1-g1) for r2_i and GAE for level 2
    r2_i = player.values[i].detach() * (1 - args.gamma)
    delta_t2 = (
        r2_i
        + args.gamma2 * player.values2[i + 1].data
        - player.values2[i].data
    )
    gae2 = gae2 * args.gamma2 * args.tau + delta_t2

    return advantage2, value_loss2_i, delta_t2, gae2, r2, V2Target



def compute_losses(args, player, R, R_intrinsic, R2, gae, gae2, gae_intrinsic, *,
                   is_hierarchical, w_intrinsic=None):
    """Compute the preserved legacy hierarchy or nonhierarchical fallback.

    Args:
        args: Legacy train_version, critic discounts gamma/gamma2, tau,
            advantage mode, entropy and optional loss coefficients.
        player: Rollout buffers; value tails are already appended.
        R, R_intrinsic, R2: Caller-prepared bootstrap returns.
        gae, gae2, gae_intrinsic: Initial GAE tensors with caller device/dtype.
        is_hierarchical: Selects the legacy two-policy path.
        w_intrinsic: Fallback-only gate; may be None for the hierarchy path.

    The hierarchy computes level-one discounted environment returns and
    level-two v1/v2 targets. Actor one accumulates external delta1 + delta2
    in TD GAE; actor two uses its separate gae2. Advantage mode rejects a
    hierarchical delta2 rather than silently changing that algorithm.
    Optional empirical correction divides actor-one advantage by detached
    action probability plus epsilon. Nonhierarchical mode delegates to
    compute_oracle_losses, preserving its intrinsic/oracle behavior.

    KL terms are weighted and summed over available rollout entries.
    Hierarchical total = policy1 + policy2 + 0.5 * (value1 + value2) + KL
    + restoration. Fallback total additionally weights its intrinsic value
    by 0.5 * w_intrinsic. Per-step value sums already include factor 0.5.

    Returns:
        Total, policy1, combined external value, intrinsic value, restoration,
        KL and cosine diagnostics. The returned policy excludes policy2
        although hierarchical total includes it; sums are not batch means.
        No backward, memory commit or parameter update occurs here.
    """
    policy_loss = 0
    value_loss = 0
    value_intrinsic_loss = 0
    restoration_loss = 0
    policy_loss2 = 0
    value_loss2 = 0
    cosine_const_values = []

    # Determine which train version to use for level 2 calculations
    train_version = getattr(args, 'train_version', 'v1')
    use_train_v2 = (train_version == 'v2')

    # trainv2: init r2 and V2Target at the start of the batch
    if is_hierarchical and use_train_v2:
        # r2 = (1-g1)*V1[H].detach() - w last value (botstrap)
        r2 = (1 - args.gamma) * player.values[-1].detach()
        # V2Target = V2[H].detach() - use the last value2 (bootstrap)
        V2Target = player.values2[-1].detach()

    for i in reversed(range(len(player.rewards))):
        if not is_hierarchical:
            continue
        R = args.gamma * R + player.rewards[i]
        advantage = R - player.values[i]
        value_loss = value_loss + 0.5 * advantage.pow(2)

        # Generalized Advantage Estimataion 1
        if args.delta_t_mode == 'advantage':
            delta_t = advantage.detach()
        else:
            delta_t = (
                player.rewards[i]
                + args.gamma * player.values[i + 1].data
                - player.values[i].data
            )

        delta_t_intrinsic = 0.0

        # Level 2 loss
        delta_t2 = None
        if is_hierarchical and len(player.values2) > i and len(player.log_probs2) > i:
            if use_train_v2:
                (
                    advantage2,
                    value_loss2_i,
                    delta_t2,
                    gae2,
                    r2,
                    V2Target
                ) = compute_level2_loss_v2(
                    args, player, i, r2, V2Target, gae2
                )
                value_loss2 = value_loss2 + value_loss2_i
            else:
                (
                    advantage2,
                    value_loss2_i,
                    delta_t2,
                    gae2,
                    R2
                ) = compute_level2_loss_v1(
                    args, player, i, gae2, R2
                )
                value_loss2 = value_loss2 + value_loss2_i

        # For actor1, use sum of delta_t and delta_t2 (if hierarchical)
        if args.delta_t_mode == 'advantage':
            if delta_t2 is not None:
                raise ValueError('delta_t_mode=advantage does not support hierarchical delta_t2')
            gae = delta_t
            gae_intrinsic = delta_t_intrinsic
        elif delta_t2 is not None:
            gae = gae * args.gamma * args.tau + (delta_t + delta_t2)
        else:
            gae = gae * args.gamma * args.tau + delta_t

        if args.delta_t_mode == 'td':
            gae_intrinsic = gae_intrinsic * args.gamma * args.tau + delta_t_intrinsic
        policy_advantage = gae + gae_intrinsic
        if args.empirical_distribution_correction:
            policy_advantage = policy_advantage / (player.log_probs[i].detach().exp() + args.empirical_distribution_correction_epsilon)
        policy_loss = (
            policy_loss
            - (player.log_probs[i] * policy_advantage)
            - (args.entropy_coef * player.entropies[i])
        )

        # Actor2 loss (only for hierarchical)
        if is_hierarchical and len(player.log_probs2) > i:
            policy_loss2 = (
                policy_loss2
                - (player.log_probs2[i] * gae2)
                - (args.entropy_coef * player.entropies2[i])
            )

    if not is_hierarchical:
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
        batch_size = len(player.rewards)
        for i in range(len(player.rewards)):
            if args.w_kld_loss > 0 and len(player.kls) > i:
                kld_loss += args.w_kld_loss * player.kls[i]

    # Combine critic1 loss with critic2 loss
    if is_hierarchical:
        value_loss = value_loss + value_loss2

    # Total loss: actor1 + actor2 + combined critic loss
    if is_hierarchical:
        total_loss = policy_loss + policy_loss2 + 0.5 * value_loss + kld_loss + restoration_loss
    else:
        total_loss = policy_loss + 0.5 * value_loss + kld_loss + restoration_loss + 0.5 * value_intrinsic_loss * w_intrinsic

    return (total_loss, policy_loss, value_loss, value_intrinsic_loss, restoration_loss, kld_loss, cosine_const_values)
