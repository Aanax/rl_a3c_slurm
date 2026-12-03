"""Preserve the historical tuple-output rollout collector.

This compatibility path predates explicit memory mappings. Models may mutate
their own recurrence attributes during a forward; terminal handling clears the
known attributes in place. The named-output agents implement a separate state
contract and must be used for current one-level and two-level models.
"""

from __future__ import division
import os
os.environ["OMP_NUM_THREADS"] = "1"
import torch
import torch.nn.functional as F
from torch.autograd import Variable
import model as model_module


class Agent(object):
    """Retain historical tuple dispatch and model-owned recurrence behavior.

    The eight-field hierarchy layout is value1, logits1, hx, cx, two unused
    entries, value2 and logits2. Named-output models use the separate agents.

    Other historical training branches accept four fields (value, logits,
    hx, cx), five (plus oracle prediction), or six (plus intrinsic value or
    KL, distinguished by model class). A future-shared capability may add a
    trailing detached target. The retained oracle-two-level branch expects
    thirteen fields, including its sampled option and both feature targets.
    These branches retain their original control flow and limitations.

    Observations are stored unbatched; model calls use a batch of one. Policy
    logits normally have shape ``[1, num_actions]`` and values ``[1, 1]``.
    Rollout buffers retain training graphs, while feature targets are detached.
    No explicit agent-owned ``memory_state`` or detach method is provided.
    """

    def __init__(self, model, env, args, state):
        """Initialize the historical rollout buffers and recurrent handles.

        Keep the supplied observation tensor as ``state`` and initialize hx/cx
        to None. ``args.hidden_size`` determines evaluation reset tensors;
        callers may assign ``gpu_id`` after construction.
        """
        self.model = model
        self.env = env
        self.state = state
        self.hx = None
        self.cx = None
        self.eps_len = 0
        self.args = args
        self.values = []
        self.values2 = []  # V2 values for hierarchical models
        self.values_intrinsic = []
        self.values_intrinsic2 = []
        self.log_probs = []
        self.log_probs2 = []  # Actor2 log probs for hierarchical models
        self.rewards = []
        self.entropies = []
        self.entropies2 = []  # Actor2 entropies for hierarchical models
        self.actions2 = []
        self.x_restoreds = []
        self.oracle2_preds = []
        self.s1_states = []
        self.s2_states = []
        self.option_end_values = []
        self.option_end_intrinsic = []
        self.option_end_oracle = []
        self.kls = []
        self.states = []
        self.next_states = []
        self.shared_states = []
        self.done = True
        self.info = None
        self.reward = 0
        self.gpu_id = -1
        self.hidden_size = args.hidden_size

    def _store_option(self, logit2, action2, value2):
        """Record the option already sampled inside the model.

        Args:
            logit2: Option-policy logits.
            action2: Sampled option index.
            value2: Level-2 value at this step.

        Retain differentiable gathered log probabilities, entropies and values;
        the supplied integer option is recorded without being sampled again.
        """
        prob2 = F.softmax(logit2, dim=1)
        log_prob2 = F.log_softmax(logit2, dim=1)
        entropy2 = -(log_prob2 * prob2).sum(1)
        self.entropies2.append(entropy2)
        self.log_probs2.append(log_prob2.gather(1, action2))
        self.values2.append(value2)
        self.actions2.append(action2)

    def _store_hidden_transition(self, s1, s2, pred_s2):
        """Record hidden states and the level-2 oracle prediction.

        Args:
            s1: Detached shared-encoder map at this step.
            s2: Detached level-2 feature map at this step.
            pred_s2: Level-2 oracle prediction at this step.

        Preserve the supplied oracle graph. On terminal transitions append
        zero feature successors so each target sequence has T+1 entries.
        """
        self.s1_states.append(s1)
        self.s2_states.append(s2)
        self.oracle2_preds.append(pred_s2)
        if self.done:
            self.s1_states.append(torch.zeros_like(s1))
            self.s2_states.append(torch.zeros_like(s2))

    def _as_option_id(self, option_id):
        """Read one option index out of a tensor or a plain number.

        Args:
            option_id: Option index stored on the player or returned by the model.

        Returns:
            Python int option index.
        """
        if torch.is_tensor(option_id):
            return int(option_id.view(-1)[0].item())
        return int(option_id)

    def _remember_finished_option(self, state, finished_option, prior_memory):
        """Store the level-1 bootstraps of a finished option.

        Args:
            state: Observation at the boundary, shape ``[1, ...]``.
            finished_option: Option index that ended before the current step.
            prior_memory: Histories before the real forward at this observation.

        Temporarily install that history and force the old option under
        ``no_grad``. Restore current model memory in ``finally``, including
        when the probe raises, and retain only detached bootstrap predictions.
        """
        current_memory = self.model.get_memory_state()
        try:
            self.model.set_memory_state(prior_memory)
            with torch.no_grad():
                output = self.model(
                    state, self.hx, self.cx, option_index=finished_option,
                )
        finally:
            self.model.set_memory_state(current_memory)
        self.option_end_values[-1] = output[0].detach()
        self.option_end_intrinsic[-1] = output[5].detach()
        self.option_end_oracle[-1] = output[4].detach()

    def action_train(self):
        """Collect a tuple step using the retained historical dispatch.

        Call the model, sample the environment action and collect its policy
        terms. A supplied option is reused; a logits-only hierarchy samples its
        option here. Step the environment with the level-one action, convert
        its observation, and collect any terminal shared-feature encoding
        before clearing known model-owned memory attributes.

        Then clip reward to [-1, 1] and store transition tensors, optional
        predictions and two-level zero terminal targets. This method neither
        detaches ordinary rollout predictions nor resets the environment.
        Return this agent. Tuple dispatch is preserved, including its existing
        eight-field branch's intrinsic-value initialization limitation.
        """

        current_state = self.state.unsqueeze(0)
        two_level = getattr(self.model, 'is_oracle_two_level', False)
        prior_memory = self.model.get_memory_state() if two_level else None
        finished_option = None
        if two_level and self.actions2:
            finished_option = self.actions2[-1]
        model_output = self.model(
            current_state, self.hx, self.cx, None
        )
        if getattr(self.model, 'predicts_shared_diff', False) and not two_level:
            shared_t = model_output[-1].detach()
            model_output = model_output[:-1]
        else:
            shared_t = None
        pred_s2 = None
        if two_level:
            value_intrinsic2 = model_output[-4]
            s1_t = model_output[-3]
            s2_t = model_output[-2]
            pred_s2 = model_output[-1]
            (
                value, logit, self.hx, self.cx, x_restored, value_intrinsic,
                value2, logit2, action2,
            ) = model_output[:-4]
            kl = None
        elif len(model_output) == 4:
            value, logit, self.hx, self.cx = model_output
            x_restored = None
            kl = None
            value_intrinsic = None
            value2 = None
            logit2 = None
            action2 = None
        elif len(model_output) == 5:
            value, logit, self.hx, self.cx, x_restored = model_output
            kl = None
            value2 = None
            logit2 = None
            value_intrinsic = None
            action2 = None
        elif len(model_output) == 6:
            if isinstance(self.model, (model_module.A3CRules2378OracleIntrinsicCritic, model_module.A3CRules2378OracleFCIntrinsicCritic, model_module._IntrinsicCriticMixin)):
                value, logit, self.hx, self.cx, x_restored, value_intrinsic = model_output
                kl = None
            else:
                value, logit, self.hx, self.cx, x_restored, kl = model_output
                value_intrinsic = None
            value2 = None
            logit2 = None
            action2 = None
        elif len(model_output) == 8:
            # Hierarchical model: V1, a1, hx, cx, None, None, V2, a2
            value, logit, self.hx, self.cx, _, _, value2, logit2 = model_output
            x_restored = None
            kl = None
            action2 = None
        else:
            raise ValueError(f"Unexpected model output length: {len(model_output)}. Expected 4, 5, 6, or 8.")

        prob = F.softmax(logit, dim=1)
        log_prob = F.log_softmax(logit, dim=1)
        entropy = -(log_prob * prob).sum(1)
        self.entropies.append(entropy)
        action = prob.multinomial(1).data
        log_prob = log_prob.gather(1, action)

        if action2 is not None:
            if (
                finished_option is not None
                and self._as_option_id(action2) != self._as_option_id(finished_option)
            ):
                self._remember_finished_option(current_state, finished_option, prior_memory)
            self._store_option(logit2, action2, value2)
        elif logit2 is not None:
            prob2 = F.softmax(logit2, dim=1)
            log_prob2 = F.log_softmax(logit2, dim=1)
            entropy2 = -(log_prob2 * prob2).sum(1)
            self.entropies2.append(entropy2)
            action2 = prob2.multinomial(1).data
            log_prob2 = log_prob2.gather(1, action2)
            self.log_probs2.append(log_prob2)
            self.values2.append(value2)
        state, self.reward, self.done, self.info = self.env.step(
            action.item())
        if self.gpu_id >= 0:
            with torch.cuda.device(self.gpu_id):
                self.state = torch.from_numpy(state).float().cuda()
        else:
            self.state = torch.from_numpy(state).float()

        if shared_t is not None:
            self.shared_states.append(shared_t)
            if self.done:
                self.shared_states.append(
                    self.model.terminal_next_shared(self.state.unsqueeze(0))
                )

        if self.done:
            if two_level:
                self.model.reset_memory()
            if hasattr(self.model, 'running_mem'):
                self.model.running_mem = torch.zeros_like(self.model.running_mem)
            if hasattr(self.model, 'prev_x_conv'):
                self.model.prev_x_conv = None
            if hasattr(self.model, 'prev_shared'):
                self.model.prev_shared = None
            if hasattr(self.model, 'memdiff_sum'):
                self.model.memdiff_sum = None
                self.model.memdiff_count = 0
                self.model.memdiff_w = 0.0
                self.model.memdiff_w_prev = 1.0

        self.eps_len += 1
        self.reward = max(min(self.reward, 1), -1)
        self.values.append(value)
        self.values_intrinsic.append(value_intrinsic if value_intrinsic is not None else value.detach())
        self.log_probs.append(log_prob)
        self.rewards.append(self.reward)
        self.states.append(current_state)
        self.next_states.append(self.state.unsqueeze(0))
        if x_restored is not None:
            self.x_restoreds.append(x_restored)
        if pred_s2 is not None:
            self._store_hidden_transition(s1_t, s2_t, pred_s2)
            self.values_intrinsic2.append(value_intrinsic2)
            self.option_end_values.append(None)
            self.option_end_intrinsic.append(None)
            self.option_end_oracle.append(None)
        if kl is not None:
            self.kls.append(kl)
        return self

    def action_test(self):
        """Take a greedy step, resetting model memory when done on entry.

        Under ``no_grad``, zero hx/cx and attempt the historical memory resets
        when ``done`` is true. Use only the tuple's first four fields and choose
        the largest action probability. Step the environment without clipping
        reward or collecting training buffers; callers reset the environment.
        """
        with torch.no_grad():
            if self.done:
                if self.gpu_id >= 0:
                    with torch.cuda.device(self.gpu_id):
                        self.cx = torch.zeros(1, self.hidden_size).cuda()
                        self.hx = torch.zeros(1, self.hidden_size).cuda()
                else:
                    self.cx = torch.zeros(1, self.hidden_size)
                    self.hx = torch.zeros(1, self.hidden_size)
                # Reset model internal memory if applicable
                try:
                    if hasattr(self.model, 'reset_memory'):
                        self.model.reset_memory()
                    if hasattr(self.model, 'running_mem'):
                        self.model.running_mem = torch.zeros_like(self.model.running_mem)
                    if hasattr(self.model, 'prev_x_conv'):
                        self.model.prev_x_conv = None
                    if hasattr(self.model, 'prev_shared'):
                        self.model.prev_shared = None
                    if hasattr(self.model, 'memdiff_sum'):
                        self.model.memdiff_sum = None
                        self.model.memdiff_count = 0
                        self.model.memdiff_w = 0.0
                        self.model.memdiff_w_prev = 1.0
                except:
                    pass

            model_output = self.model(
                self.state.unsqueeze(0), self.hx, self.cx, None
            )
            if len(model_output) >= 4:
                # For hierarchical models (8 elements), use first 4: V1, a1, hx, cx
                # For non-hierarchical models (4-6 elements), use all available
                value, logit, self.hx, self.cx = model_output[:4]
            prob = F.softmax(logit, dim=1)
            action = prob.cpu().numpy().argmax()
        state, self.reward, self.done, self.info = self.env.step(action)
        if self.gpu_id >= 0:
            with torch.cuda.device(self.gpu_id):
                self.state = torch.from_numpy(state).float().cuda()
        else:
            self.state = torch.from_numpy(state).float()

        self.eps_len += 1
        return self

    def clear_actions(self):
        """Clear rollout buffers without changing recurrent state.

        Replace both levels' policy/value lists, oracle targets and option-end
        slots with empty lists. Keep the observation, hx/cx, model-owned memory
        and episode counters intact. Return this agent.
        """
        self.values = []
        self.values2 = []
        self.values_intrinsic = []
        self.values_intrinsic2 = []
        self.log_probs = []
        self.log_probs2 = []
        self.rewards = []
        self.entropies = []
        self.entropies2 = []
        self.actions2 = []
        self.x_restoreds = []
        self.oracle2_preds = []
        self.s1_states = []
        self.s2_states = []
        self.option_end_values = []
        self.option_end_intrinsic = []
        self.option_end_oracle = []
        self.kls = []
        self.next_states = []
        self.states = []
        self.shared_states = []
        return self
