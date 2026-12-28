"""Option-specific level-one returns and batch-wide level-two losses.

This hierarchy uses separate reward/critic discounts gamma and gamma2,
separate oracle target discounts gamma_oracle and gamma_oracle2, and
independent feature-memory discounting in the model. They are not aliases.
"""
import torch
import torch.nn.functional as F


def _option_index(option_id):
    if torch.is_tensor(option_id):
        return int(option_id.item())
    return int(option_id)


def activation_bootstrap(index, n_steps, batch_tail, plugs):
    """Value after the last execution of an option in the batch.

    Args:
        index: Step where the option executes.
        n_steps: Number of steps in the batch.
        batch_tail: Value at the state after the batch.
        plugs: Value of this option at the next state, one entry per step.

    Returns:
        Detached bootstrap.
    """
    if index + 1 >= n_steps:
        return batch_tail.detach()
    plug = plugs[index]
    if plug is None:
        raise ValueError(
            'missing bootstrap for an option that ends before the batch tail'
        )
    return plug.detach()


def option_activation_returns(active, returns, option_id, reward, gamma, bootstrap):
    """Update one backward step of every option seen so far.

    Args:
        active: Mutable flags, one per option.
        returns: Mutable targets, one per option.
        option_id: Option executing at this step.
        reward: Reward added to the executing option.
        gamma: Discount.
        bootstrap: Tail used the first time ``option_id`` is seen.

    Returns:
        Target of the executing option.
    """
    for option_k, is_active in enumerate(active):
        if option_k == option_id:
            if not is_active:
                if bootstrap is None:
                    raise ValueError('activation bootstrap is missing')
                returns[option_k] = bootstrap.detach()
                active[option_k] = True
            returns[option_k] = gamma * returns[option_k] + reward
        elif is_active:
            returns[option_k] = gamma * returns[option_k]
    return returns[option_id]


def level2_batch_return_step(running_return, reward, gamma):
    """One backward step of the level-2 return across the batch.

    Args:
        running_return: Return accumulated from later steps.
        reward: Level-2 reward at this step.
        gamma: Level-2 discount.

    Returns:
        Discounted return at this step.
    """
    return gamma * running_return + reward


def oracle_option_target(
    future_target, delta, gamma, option_ended, bootstrap=None,
):
    """Form an oracle state-change target with the implemented boundary rule.

    Args:
        future_target: Target accumulated from later rollout steps.
        delta: Current detached feature change with prediction-map shape.
        gamma: Oracle-target discount, independent of critic discounts.
        option_ended: Marks an option/episode boundary selected by the caller.
        bootstrap: Fixed-old-option prediction at a switch, if available.

    Returns:
        gamma * detached_future + delta in the ordinary or plugged case.
        At a boundary without bootstrap, returns zeros_like(delta) directly,
        rather than adding this step delta. This includes terminal boundaries.
        A supplied plug replaces the future target before discounting.
    """
    if option_ended:
        if bootstrap is None:
            return torch.zeros_like(delta)
        future_target = bootstrap
    return gamma * future_target.detach() + delta


def oracle_two_level_actor_loss(
    log_prob1, advantage_int, entropy1,
    log_prob2, advantage2, entropy2, entropy_coef,
):
    """Actor losses for the oracle two-level model.

    Args:
        log_prob1: Log-probability of the environment action.
        advantage_int: Detached internal-critic advantage.
        entropy1: Entropy of the level-1 policy.
        log_prob2: Log-probability of the sampled option.
        advantage2: Detached advantage of the level-2 policy.
        entropy2: Entropy of the option policy.
        entropy_coef: Coefficient of the entropy bonus.

    Returns:
        Tuple of level-1 and level-2 actor loss terms for one step.
    """
    policy1 = -(log_prob1 * advantage_int) - entropy_coef * entropy1
    policy2 = -(log_prob2 * advantage2) - entropy_coef * entropy2
    return policy1, policy2


def external_advantage_restoration(cosine_loss, advantage_ext, weight):
    """Scale the oracle cosine loss by the external advantage.

    Args:
        cosine_loss: Negative cosine between the decoder output and the target.
        advantage_ext: Detached external-critic advantage.
        weight: Restoration loss weight.

    Returns:
        Weighted restoration term for one step.
    """
    return weight * cosine_loss * advantage_ext


def compute_losses(args, player, R_intrinsic2, oracle_bootstrap, oracle2_bootstrap):
    """Build both levels of actor, critic and oracle losses for one rollout.

    Args:
        args: gamma/gamma2 for level-one/two critic returns, gamma_oracle/
            gamma_oracle2 for corresponding state-change targets, entropy
            coefficient and restoration weight.
        player: Aligned rollout buffers and num_options on its model. Value
            buffers include bootstrap tails; s1/s2 need one extra target.
            Option-end buffers contain fixed-old-option predictions/values.
        R_intrinsic2: Detached level-two intrinsic bootstrap tail.
        oracle_bootstrap: First-level tail prediction, or None at termination.
        oracle2_bootstrap: Second-level tail prediction, or None at termination.

    Backward traversal keeps a separate level-one external and intrinsic
    return for each option. Every already-active option discounts at each
    environment step, but only the executing option receives that reward.
    The first backward visit uses the batch tail or its option-ending plug.
    Level-two external return traverses the whole batch using
    R2 = gamma2 * R2 + (1 - gamma) * V1.detach(). V1 is the external
    prediction for the option played at this step. The detached target
    prevents level-two regression from backpropagating into that prediction.

    Oracle one accumulates s1[next] - s1[current] with gamma_oracle until an
    option/episode boundary. A switch uses the old-option oracle plug; a
    terminal boundary without a plug returns an all-zero target, including
    no local delta at that boundary. Oracle two uses per-step s2 differences
    and gamma_oracle2 across option switches, resetting to zero only at the
    episode boundary. Future target terms are detached by the helper.

    Detached cosine rewards are (1 - gamma) * cosine1 and
    (1 - gamma2) * cosine2. Level-one actor uses only its detached intrinsic
    return advantage; level-two actor uses its own detached intrinsic
    advantage. Both include entropy bonuses. External advantages weight
    oracle losses: oracle one uses detached A1 + A2, oracle two detached A2.
    Each critic receives a per-step 0.5 * prediction-error^2 loss. The
    NonCompositeCritics variant regresses the selected option's level-two Q while
    keeping policy-weighted scalar values for actor/oracle advantages.

    Returns:
        (total, policy1, external_value1_plus_2, intrinsic_value1_plus_2,
        restoration1_plus_2, zero_KL, cosine1_diagnostics). Total also includes
        policy2, although the returned/logged policy field contains policy1
        only. Total weights each combined value sum by an additional 0.5.
        All losses are sums over steps; there is no averaging or optimizer
        update here.
    """
    policy_loss = 0
    value_loss = 0
    value_intrinsic_loss = 0
    value_intrinsic2_loss = 0
    restoration_loss = 0
    policy_loss2 = 0
    value_loss2 = 0
    cosine_const_values = []
    option_values = getattr(player, 'option_values', {})

    def critic_prediction(key, values, index):
        selected = option_values.get(key)
        return selected[index] if selected else values[index]

    if len(player.rewards) > 0:
        if len(player.s1_states) != len(player.rewards) + 1:
            raise ValueError('s1 transitions are misaligned')
        if len(player.s2_states) != len(player.rewards) + 1:
            raise ValueError('s2 transitions are misaligned')
        if oracle_bootstrap is None:
            G_t = torch.zeros_like(player.x_restoreds[-1])
        else:
            G_t = oracle_bootstrap
        if oracle2_bootstrap is None:
            G2 = torch.zeros_like(player.oracle2_preds[-1])
        else:
            G2 = oracle2_bootstrap
        num_options = player.model.num_options
        active_ext = [False] * num_options
        returns_ext = [None] * num_options
        active_int = [False] * num_options
        returns_int = [None] * num_options
        external_batch_tail = player.values[-1].detach()
        intrinsic_batch_tail = player.values_intrinsic[-1].detach()
        R2 = player.values2[-1].detach()
    for i in reversed(range(len(player.rewards))):
        option_id = _option_index(player.actions2[i])
        n_steps = len(player.rewards)
        # --- Level 1 external critic ------------------------------------
        # An option's first backward visit starts where it stopped: the batch
        # tail or its saved value at an option switch. Every active option is
        # discounted each step; only the executing option receives this reward.
        external_tail = None
        if not active_ext[option_id]:
            external_tail = activation_bootstrap(
                i, n_steps, external_batch_tail,
                player.option_end_values,
            )
        R1 = option_activation_returns(
            active_ext, returns_ext, option_id,
            player.rewards[i], args.gamma, external_tail,
        )
        advantage = R1 - player.values[i]
        value_loss = value_loss + 0.5 * advantage.pow(2)

        delta_t = advantage.detach()

        # --- Level 2 external critic ------------------------------------
        # Its reward is the detached selected level-one value scaled by (1 - gamma),
        # integrated across the whole batch rather than cut at option switches.
        playing_value = player.values[i].detach()
        R2 = args.gamma2 * R2 + (1.0 - args.gamma) * playing_value
        # R2 = args.gamma2 * R2 + (1.0 - args.gamma) * R1
        advantage2 = R2 - player.values2[i]
        delta2 = advantage2.detach()
        critic_error2 = R2 - critic_prediction('value2', player.values2, i)
        value_loss2 = value_loss2 + 0.5 * critic_error2.pow(2)

        # --- Oracle 1 ---------------------------------------------------
        # Target: discounted s1 changes until the current option ends. A switch
        # uses the finished option's guess at the boundary; a lost life gives
        # a zero target, including no local delta at that terminal boundary.
        episode_ended = player.done and i + 1 == len(player.rewards)
        option_ended = (
            i + 1 < n_steps
            and option_id != _option_index(player.actions2[i + 1])
        )
        oracle_plug = None
        if option_ended:
            oracle_plug = player.option_end_oracle[i]
        G_t = oracle_option_target(
            G_t,
            player.s1_states[i + 1] - player.s1_states[i],
            args.gamma_oracle,
            option_ended or episode_ended,
            oracle_plug,
        )
        G_const = G_t.detach().view(-1)

        cosine_const = F.cosine_similarity(
            player.x_restoreds[i].detach().view(-1),
            G_const,
            dim=0
        ).squeeze(0)
        cosine_const_values.append(cosine_const.item())
        oracle_r = (1.0 - args.gamma) * cosine_const

        # --- Level 1 intrinsic critic -----------------------------------
        # Detached cosine is reward, not an additional oracle gradient path.
        intrinsic_tail = None
        if not active_int[option_id]:
            intrinsic_tail = activation_bootstrap(
                i, n_steps, intrinsic_batch_tail,
                player.option_end_intrinsic,
            )
        R_intrinsic = option_activation_returns(
            active_int, returns_int, option_id,
            oracle_r, args.gamma, intrinsic_tail,
        )
        intrinsic_advantage = R_intrinsic - player.values_intrinsic[i]
        value_intrinsic_loss = value_intrinsic_loss + 0.5 * intrinsic_advantage.pow(2)

        delta_t_intrinsic = intrinsic_advantage.detach()

        cosine_restoreds = -F.cosine_similarity(
            player.x_restoreds[i].view(-1),
            G_const,
            dim=0,
        )
        restoration_loss = restoration_loss + external_advantage_restoration(
            cosine_restoreds, delta_t + delta2, args.w_restoration_loss
        )

        # --- Oracle 2 ---------------------------------------------------
        # Target: discounted s2 changes. Options do not matter here; only
        # episode termination cuts this target to zero.
        batch_ended = player.done and i + 1 == len(player.rewards)
        G2 = oracle_option_target(
            G2,
            player.s2_states[i + 1] - player.s2_states[i],
            args.gamma_oracle2,
            batch_ended,
        )
        cosine2 = -F.cosine_similarity(
            player.oracle2_preds[i].view(-1),
            G2.detach().view(-1),
            dim=0,
        )
        restoration_loss = restoration_loss + external_advantage_restoration(
            cosine2, delta2, args.w_restoration_loss,
        )
        # --- Level 2 intrinsic critic -----------------------------------
        # Its own detached cosine reward is scaled by (1 - gamma2).
        cosine_const2 = F.cosine_similarity(
            player.oracle2_preds[i].detach().view(-1),
            G2.detach().view(-1),
            dim=0,
        ).squeeze(0)
        oracle_r2 = (1.0 - args.gamma2) * cosine_const2
        R_intrinsic2 = level2_batch_return_step(
            R_intrinsic2, oracle_r2, args.gamma2,
        )
        advantage_intrinsic2 = R_intrinsic2 - player.values_intrinsic2[i]
        value_intrinsic2_loss = (
            value_intrinsic2_loss + 0.5 * (
                R_intrinsic2 - critic_prediction('value_intrinsic2', player.values_intrinsic2, i)
            ).pow(2)
        )

        # --- Actors -----------------------------------------------------
        # Both actors follow their level's detached intrinsic advantage.
        # External advantages weight the oracle losses above, not the actors.
        gae = delta_t
        gae_intrinsic = delta_t_intrinsic
        policy1_i, policy2_i = oracle_two_level_actor_loss(
            player.log_probs[i],
            gae_intrinsic,
            player.entropies[i],
            player.log_probs2[i],
            advantage_intrinsic2.detach(),
            player.entropies2[i],
            args.entropy_coef,
        )
        policy_loss = policy_loss + policy1_i
        policy_loss2 = policy_loss2 + policy2_i

    kld_loss = 0

    # Combined value logs include both levels; policy logging retains level one.
    value_loss = value_loss + value_loss2
    value_intrinsic_loss = value_intrinsic_loss + value_intrinsic2_loss
    total_loss = (
        policy_loss
        + policy_loss2
        + 0.5 * value_loss
        + 0.5 * value_intrinsic_loss
        + kld_loss
        + restoration_loss
    )

    return (total_loss, policy_loss, value_loss, value_intrinsic_loss, restoration_loss, kld_loss, cosine_const_values)
