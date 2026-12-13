"""Prepare option-conditioned two-level tails with independent histories."""
import torch
from agent import TwoLevelAgent
from loss.two_level import compute_losses
from .base import BaseTrainer


def bootstrap_model(player):
    """Evaluate the current state without committing recurrent history.

    Returns the named model output under no_grad. The Agent retains its
    state; the two-level path also fixes the last executed option.
    """
    monitor_length = len(player.model.s_values) if player.model.monitor_s else None
    try:
        with torch.no_grad():
            return player.model(
                player.state.unsqueeze(0), player.hx, player.cx,
                memory_state=player.memory_state, option_index=player.actions2[-1],
            )
    finally:
        # Bootstrap reads the next observation only to close this rollout's
        # losses. Its eventual real step records it once in episode monitoring.
        if monitor_length is not None:
            del player.model.s_values[monitor_length:]


class TwoLevelTrainer(BaseTrainer):
    """Prepare option-conditioned two-level tails with independent histories.

    BaseTrainer owns setup, real-step rollout/update order and monitoring.
    This subclass supplies its actual Agent and loss-tail preparation.
    """

    agent_class = TwoLevelAgent

    def _compute_batch_losses(self):
        """Prepare both critic/oracle tails and return seven loss fields.

        A nonterminal bootstrap fixes the last option and discards returned
        memory. It adds detached s1/s2 targets and external/intrinsic value
        tails for both levels. Terminal critic tails remain zero and oracle
        tails None; terminal feature successors were recorded by the Agent.
        loss.two_level receives the level-two intrinsic tail and both oracle
        tails after all value buffers have their extra bootstrap entry.
        """
        args = self.args
        player = self.player
        gpu_id = self.gpu_id
        if gpu_id >= 0:
            with torch.cuda.device(gpu_id):
                R = torch.zeros(1, 1).cuda()
                R_intrinsic = torch.zeros(1, 1).cuda()
                gae = torch.zeros(1, 1).cuda()
                R2 = torch.zeros(1, 1).cuda()
                R_intrinsic2 = torch.zeros(1, 1).cuda()
                gae2 = torch.zeros(1, 1).cuda()
                gae_intrinsic = torch.zeros(1, 1).cuda()
        else:
            R = torch.zeros(1, 1)
            R_intrinsic = torch.zeros(1, 1)
            gae = torch.zeros(1, 1)
            R2 = torch.zeros(1, 1)
            R_intrinsic2 = torch.zeros(1, 1)
            gae2 = torch.zeros(1, 1)
            gae_intrinsic = torch.zeros(1, 1)
        oracle_bootstrap = None
        oracle2_bootstrap = None
        if not player.done:
            # Keep the option that played last: it has not ended at a rollout
            # boundary. This forward reads current history without committing it.
            model_output = bootstrap_model(player)
            value = model_output['value']
            R = value.detach()
            R_intrinsic = model_output['value_intrinsic'].detach()
            R2 = model_output['value2'].detach()
            oracle_bootstrap = model_output['oracle1_prediction'].detach()
            oracle2_bootstrap = model_output['oracle2_prediction'].detach()
            player.s1_states.append(model_output['s1'])
            player.s2_states.append(model_output['s2'])
            R_intrinsic2 = model_output['value_intrinsic2'].detach()
        player.values.append(R)
        player.values_intrinsic.append(R_intrinsic)
        player.values2.append(R2)
        player.values_intrinsic2.append(R_intrinsic2)
        return compute_losses(
            args, player, R_intrinsic2, oracle_bootstrap, oracle2_bootstrap,
        )


def train(rank, args, shared_model, optimizer, env_conf, frames_total):
    """Run TwoLevelTrainer with the unchanged multiprocessing target API."""
    return TwoLevelTrainer(
        rank, args, shared_model, optimizer, env_conf, frames_total,
    ).run()
