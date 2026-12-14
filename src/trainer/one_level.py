"""Prepare single-level bootstrap tails and detach Agent-owned history."""
import torch
from agent import OneLevelAgent
from loss.one_level import compute_losses
from .base import BaseTrainer


def bootstrap_model(player):
    """Evaluate the current state without committing recurrent history.

    Returns the named model output under no_grad. The Agent retains its
    current state and decides whether to use the returned targets.
    """
    monitor_length = len(player.model.s_values) if player.model.monitor_s else None
    try:
        with torch.no_grad():
            return player.model(player.state.unsqueeze(0), player.hx, player.cx,
                                memory_state=player.memory_state)
    finally:
        # The tail will be observed by a real step in the next rollout. Keep
        # episode monitoring aligned with real observations, as in TwoLevel.
        if monitor_length is not None:
            del player.model.s_values[monitor_length:]


class OneLevelTrainer(BaseTrainer):
    """Prepare single-level bootstrap tails and detach Agent-owned history.

    BaseTrainer owns setup, real-step rollout/update order and monitoring.
    This subclass supplies its actual Agent and loss-tail preparation.
    """

    agent_class = OneLevelAgent

    def _compute_batch_losses(self):
        """Prepare detached single-level tails and return seven loss fields.

        Terminal value tails stay zero. Otherwise bootstrap_model reads the
        Agent's history without committing its returned state and appends a
        detached shared-feature target when supplied by the model. Intrinsic
        capability initializes the terminal gate; an actual bootstrap head
        determines the nonterminal gate, including frozen intrinsic heads.
        Value tails are appended before loss.one_level builds its objective.
        """
        args = self.args
        player = self.player
        gpu_id = self.gpu_id
        if gpu_id >= 0:
            with torch.cuda.device(gpu_id):
                R = torch.zeros(1, 1).cuda()
                R_intrinsic = torch.zeros(1, 1).cuda()
        else:
            R = torch.zeros(1, 1)
            R_intrinsic = torch.zeros(1, 1)
        w_intrinsic = float(player.has_intrinsic_critic)
        if not player.done:
            model_output = bootstrap_model(player)
            if 'shared_state' in model_output:
                player.shared_states.append(model_output['shared_state'].detach())
            value = model_output['value']
            R = value.detach()
            if model_output['value_intrinsic'] is not None:
                R_intrinsic = model_output['value_intrinsic'].detach()
                w_intrinsic = 1.0
            else:
                R_intrinsic = value.detach()
                w_intrinsic = 0.0
        player.values.append(R)
        player.values_intrinsic.append(R_intrinsic)
        return compute_losses(
            args, player, R, R_intrinsic, w_intrinsic,
        )

    def _after_update(self):
        """Detach Agent history, then optionally orthogonalize shared weights."""
        super()._after_update()
        if hasattr(self.shared_model, 'orthogonalize_conv4'):
            self.shared_model.orthogonalize_conv4()


def train(rank, args, shared_model, optimizer, env_conf, frames_total):
    """Run OneLevelTrainer with the unchanged multiprocessing target API."""
    return OneLevelTrainer(
        rank, args, shared_model, optimizer, env_conf, frames_total,
    ).run()
