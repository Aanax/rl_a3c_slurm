"""Preserve tuple bootstrap, fixed intrinsic gate and legacy model memory."""
import torch
import model
from agent import LegacyAgent
from loss.legacy import compute_losses
from .base import BaseTrainer


class LegacyTrainer(BaseTrainer):
    """Preserve tuple bootstrap, fixed intrinsic gate and legacy model memory.

    BaseTrainer owns setup, real-step rollout/update order and monitoring.
    This subclass supplies its actual Agent and loss-tail preparation.
    """

    agent_class = LegacyAgent

    def _compute_batch_losses(self):
        """Preserve tuple bootstrap and legacy loss arguments in their order.

        Initialize the terminal intrinsic gate by model type. Nonterminal
        bootstrap retains the type-plus-output-length gate, never inferring
        capability from requires_grad. Only the shared-feature mixin fallback
        saves/restores temporal attributes; legacy hierarchy memory can still
        advance during bootstrap. Hierarchical buffers get an R2 tail and
        pass no intrinsic gate to loss.legacy. Return its seven loss fields.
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
                gae2 = torch.zeros(1, 1).cuda()
                gae_intrinsic = torch.zeros(1, 1).cuda()
        else:
            R = torch.zeros(1, 1)
            R_intrinsic = torch.zeros(1, 1)
            gae = torch.zeros(1, 1)
            R2 = torch.zeros(1, 1)
            gae2 = torch.zeros(1, 1)
            gae_intrinsic = torch.zeros(1, 1)
        # Terminal batches have no bootstrap output to set this gate.
        w_intrinsic = float(isinstance(player.model, (
            model.A3CRules2378OracleIntrinsicCritic,
            model.A3CRules2378OracleFCIntrinsicCritic,
            model._IntrinsicCriticMixin,
        )))
        model_output = None
        if not player.done:
            bootstrap_shared_state = None
            if isinstance(player.model, model._SharedFeatureDiffMixin):
                bootstrap_shared_state = (
                    player.model.prev_shared,
                    player.model.memdiff_sum,
                    player.model.memdiff_count,
                    player.model.memdiff_w,
                    player.model.memdiff_w_prev,
                )
            try:
                state = player.state
                model_output = player.model(
                    state.unsqueeze(0), player.hx, player.cx
                )
                if isinstance(player.model, model._FutureSharedDiffTargetMixin):
                    player.shared_states.append(model_output[-1].detach())
                value = model_output[0]
                R = value.detach()
                if isinstance(player.model, (model.A3CRules2378OracleIntrinsicCritic, model.A3CRules2378OracleFCIntrinsicCritic, model._IntrinsicCriticMixin)) and len(model_output) >= 6:
                    R_intrinsic = model_output[5].detach()
                    w_intrinsic = 1.0
                else:
                    R_intrinsic = value.detach()
                    w_intrinsic = 0.0
                # For hierarchical models, also get V2
                if len(model_output) >= 8:
                    value2 = model_output[6]
                    R2 = value2.detach()
            finally:
                if bootstrap_shared_state is not None:
                    (player.model.prev_shared,
                     player.model.memdiff_sum,
                     player.model.memdiff_count,
                     player.model.memdiff_w,
                     player.model.memdiff_w_prev) = bootstrap_shared_state
        player.values.append(R)
        player.values_intrinsic.append(R_intrinsic)
        # Check if model is hierarchical (has V2 and a2 outputs)
        # If values2 was populated during action_train, model is hierarchical
        is_hierarchical = len(player.values2) > 0
        if is_hierarchical:
            # Append final R2 to match the final R we just appended
            # If episode is done, R2 remains zeros (bootstrap value)
            player.values2.append(R2)
        return compute_losses(
            args, player, R, R_intrinsic, R2, gae, gae2, gae_intrinsic,
            is_hierarchical=is_hierarchical,
            w_intrinsic=None if is_hierarchical else w_intrinsic,
        )

    def _after_update(self):
        """Retain model-owned detach/reset and optional orthogonalization.

        Unlike the named-output agents, legacy models own this history.
        This hook preserves existing reset behavior without repairing the
        separate legacy eight-field Agent limitation.
        """
        player = self.player
        shared_model = self.shared_model
        # Prevent the next batch from reusing a graph freed by this update.
        if getattr(player.model, 'prev_shared', None) is not None:
            player.model.prev_shared = player.model.prev_shared.detach()
        if getattr(player.model, 'memdiff_sum', None) is not None:
            player.model.memdiff_sum = player.model.memdiff_sum.detach()

        # Reset memory for models with memory when starting new batch
        if hasattr(player.model, 'reset_memory'):
            player.model.reset_memory()

        if hasattr(shared_model, 'orthogonalize_conv4'):
            shared_model.orthogonalize_conv4()


def train(rank, args, shared_model, optimizer, env_conf, frames_total):
    """Run LegacyTrainer with the unchanged multiprocessing target API."""
    return LegacyTrainer(
        rank, args, shared_model, optimizer, env_conf, frames_total,
    ).run()
