"""Collect two-level policies, feature targets and option-boundary plugs.

The real forward samples the option inside the model. At an option switch a
second, gradient-free forward evaluates the old option using memory from before
the real forward. Only its detached bootstrap predictions are kept; its next
memory is discarded so the observation advances recurrence once.
"""

import torch
import torch.nn.functional as F

from .base import BaseAgent


class TwoLevelAgent(BaseAgent):
    """Collect both levels while BaseAgent owns and commits feature memory.

    Additional required output keys are ``value2``, ``option_logits``,
    ``option``, ``value_intrinsic2``, ``s1``, ``s2`` and ``oracle2_prediction``.
    Values use ``[1, 1]``, logits ``[1, num_options]`` and the sampled integer
    option ``[1, 1]``. For the supported encoder, detached targets s1 and s2
    have shapes ``[1, 64, 4, 4]`` and ``[1, 32, 4, 4]``; their corresponding
    oracle predictions retain gradients in training.

    Each option-end buffer has one slot per transition, initially None. A
    switch fills the preceding slot with values for the finished option at
    the current observation. Batch-tail bootstraps are handled by the trainer.
    """

    def _remember_finished_option(self, state, finished_option, prior_memory):
        """Probe a finished option from prior memory without committing state.

        Detached values and oracle predictions fill the preceding step's plugs.
        ``prior_memory`` is the state before the current observation's real
        forward, even though the agent has already committed the real result.
        The probe forces ``finished_option`` and runs under ``no_grad``;
        neither its memory output nor its recurrent handles are committed.
        """
        monitor_length = len(self.model.s_values) if self.model.monitor_s else None
        try:
            with torch.no_grad():
                output = self.model(
                    state, self.hx, self.cx, memory_state=prior_memory,
                    option_index=finished_option,
                )
        finally:
            # A probe re-encodes an observation already recorded by the real
            # step. Keep episode monitoring aligned with environment steps,
            # including when the auxiliary forward raises an exception.
            if monitor_length is not None:
                del self.model.s_values[monitor_length:]
        self.option_end_values[-1] = output['value'].detach()
        self.option_end_intrinsic[-1] = output['value_intrinsic'].detach()
        self.option_end_oracle[-1] = output['oracle1_prediction'].detach()

    def _record_policy(self, output, state, prior_memory):
        """Record the sampled option and probe its predecessor at a switch.

        First record the environment action through BaseAgent. Compare the
        model's option against the preceding rollout option and fill its plugs
        if changed, then gather this option's differentiable log probability
        and entropy. Do not sample the option a second time here.
        """
        action = super()._record_policy(output, state, prior_memory)
        option = output['option']
        if self.actions2 and int(option.item()) != int(self.actions2[-1].item()):
            self._remember_finished_option(state, self.actions2[-1], prior_memory)
        logits = output['option_logits']
        prob = F.softmax(logits, dim=1)
        log_prob = F.log_softmax(logits, dim=1)
        self.entropies2.append(-(log_prob * prob).sum(1))
        self.log_probs2.append(log_prob.gather(1, option))
        self.values2.append(output['value2'])
        self.actions2.append(option)
        if 'option_value2' in output:
            for key in ('value2', 'value_intrinsic2'):
                self.option_values[key].append(output['option_' + key].gather(1, option))
        return action

    def _record_transition(self, output, current_state):
        """Store both levels, adding zero terminal feature targets before reset.

        Append model-supplied detached s1/s2 targets and differentiable oracle2
        and intrinsic2 predictions. A terminal transition appends zero feature
        successors, yielding T+1 targets without encoding a terminal frame.
        Finally reserve None slots for possible future finished-option probes.
        BaseAgent resets feature memory only after this method returns.
        """
        super()._record_transition(output, current_state)
        self.s1_states.append(output['s1'])
        self.s2_states.append(output['s2'])
        self.oracle2_preds.append(output['oracle2_prediction'])
        if self.done:
            self.s1_states.append(torch.zeros_like(output['s1']))
            self.s2_states.append(torch.zeros_like(output['s2']))
        self.values_intrinsic2.append(output['value_intrinsic2'])
        self.option_end_values.append(None)
        self.option_end_intrinsic.append(None)
        self.option_end_oracle.append(None)

    def clear_actions(self):
        """Clear both levels' rollout buffers without resetting feature memory.

        Drop option history, target sequences and all option-end plugs along
        with the base buffers. The next rollout supplies its own batch-tail
        bootstraps; feature recurrence and episode state continue unchanged.
        """
        super().clear_actions()
        self.values2 = []
        self.values_intrinsic2 = []
        self.log_probs2 = []
        self.entropies2 = []
        self.actions2 = []
        self.oracle2_preds = []
        self.s1_states = []
        self.s2_states = []
        self.option_end_values = []
        self.option_end_intrinsic = []
        self.option_end_oracle = []
        self.option_values = {key: [] for key in ('value2', 'value_intrinsic2')}
        return self
