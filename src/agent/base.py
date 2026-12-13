"""Collect environment transitions for models returning named outputs.

The agent stores observations without a batch dimension and adds one for model
calls. Training buffers retain differentiable policy, value and oracle tensors;
feature-memory tensors also retain their graphs until the trainer detaches them.
Subclasses add target collection without changing the common action lifecycle.
"""

from __future__ import division
import os
os.environ["OMP_NUM_THREADS"] = "1"

import torch
import torch.nn.functional as F


class BaseAgent(object):
    """Own rollout buffers and recurrent state for named-output models.

    Real actions commit the returned memory mapping without detaching its graph.
    Trainers detach at rollout boundaries; terminal training transitions record
    their targets before resetting memory. Clearing buffers preserves memory.

    The common output keys are ``value``, ``action_logits``, ``hx``, ``cx``,
    ``oracle1_prediction``, ``value_intrinsic``, ``kl`` and ``memory_state``.
    For the single-environment rollout, values are normally ``[1, 1]`` and
    action logits ``[1, num_actions]``. Optional predictions, intrinsic values
    and KL terms use ``None`` when absent; recurrent-handle and prediction
    shapes depend on the model.

    ``memory_state`` is a flat mapping, initially empty. Feature-difference
    models return ``prev_shared``, ``memdiff_sum``, ``memdiff_count``,
    ``memdiff_w`` and ``memdiff_w_prev``; two-level models add four
    ``memdiff2_*`` entries. Stateless models return an empty mapping. The model
    computes the next mapping; the agent decides whether to commit it.
    """

    def __init__(self, model, env, args, state):
        """Initialize an empty rollout; allow assigning the model later.

        ``state`` is an unbatched observation tensor. ``args.hidden_size``
        determines the zero recurrent handles used when evaluation starts an
        episode. ``gpu_id`` starts at -1 and may be assigned by the trainer.
        """
        self.model = model
        self.env = env
        self.state = state
        self.hx = self.cx = None
        self.eps_len = 0
        self.args = args
        self.done = True
        self.info = None
        self.reward = 0
        self.gpu_id = -1
        self.hidden_size = args.hidden_size
        self.memory_state = {}
        self.has_intrinsic_critic = False
        self.clear_actions()

    def reset_memory(self):
        """Discard feature history without changing rollout buffers or hx/cx.

        Replacing the mapping with ``{}`` requests model defaults on the next
        forward. Resetting recurrent handles is a separate caller operation.
        """
        self.memory_state = {}

    def detach_memory(self):
        """Cut memory tensor graphs at a rollout boundary, retaining values.

        Build a fresh flat mapping with detached tensors and unchanged scalar
        counters and weights. This does not detach rollout buffers or hx/cx,
        and it does not clone tensor storage.
        """
        self.memory_state = {
            name: value.detach() if torch.is_tensor(value) else value
            for name, value in self.memory_state.items()
        }

    def _forward_model(self, state):
        """Read current memory without committing the returned mapping.

        ``state`` includes the batch dimension. This call alone neither sets
        ``memory_state`` nor updates hx/cx; action methods commit those outputs.
        """
        return self.model(state, self.hx, self.cx, memory_state=self.memory_state)

    def _record_policy(self, output, state, prior_memory):
        """Sample an action and retain its log probability and entropy.

        Softmax acts on the action dimension. The sampled ``[1, 1]`` integer
        tensor has no policy gradient; its gathered log probability and the
        ``[1]`` entropy retain the logits' graph. ``prior_memory`` is available
        for subclass probes at the current observation.
        """
        prob = F.softmax(output['action_logits'], dim=1)
        log_prob = F.log_softmax(output['action_logits'], dim=1)
        self.entropies.append(-(log_prob * prob).sum(1))
        action = prob.multinomial(1).data
        self.log_probs.append(log_prob.gather(1, action))
        return action

    def _record_transition(self, output, current_state):
        """Store tensors and a detached fallback for absent intrinsic values.

        The environment has already stepped: ``current_state`` is batched s_t,
        and ``self.state.unsqueeze(0)`` is s_{t+1}, including a terminal frame.
        Values and present oracle/KL outputs retain autograd history. Missing
        oracle and KL heads contribute no buffer entry.
        """
        value = output['value']
        intrinsic = output['value_intrinsic']
        self.values.append(value)
        self.values_intrinsic.append(intrinsic if intrinsic is not None else value.detach())
        self.rewards.append(self.reward)
        self.states.append(current_state)
        self.next_states.append(self.state.unsqueeze(0))
        if output['oracle1_prediction'] is not None:
            self.x_restoreds.append(output['oracle1_prediction'])
        if output['kl'] is not None:
            self.kls.append(output['kl'])

    def _step_environment(self, action):
        """Advance the environment and place the observation on the agent device.

        Consume the four-result ``step(action)`` API and convert its NumPy
        observation to a float tensor. Reward clipping belongs to training,
        so evaluation keeps the environment's original reward.
        """
        state, self.reward, self.done, self.info = self.env.step(action)
        if self.gpu_id >= 0:
            with torch.cuda.device(self.gpu_id):
                self.state = torch.from_numpy(state).float().cuda()
        else:
            self.state = torch.from_numpy(state).float()

    def action_train(self):
        """Commit one sampled step, recording terminal targets before reset.

        Save the pre-forward memory for option probes, commit the real forward,
        sample an action, then step the environment. Clip reward to [-1, 1]
        before storing the transition. Subclass target collection runs while
        the committed memory is still available; a terminal step then clears
        feature memory. No per-step detach or environment reset occurs here.

        Intrinsic-critic presence comes from the returned value being non-None,
        independently of whether that value currently requires gradients.
        Return this agent for chained calls.
        """
        state = self.state.unsqueeze(0)
        prior_memory = self.memory_state
        output = self._forward_model(state)
        self.memory_state = output['memory_state']
        self.hx, self.cx = output['hx'], output['cx']
        self.has_intrinsic_critic = output['value_intrinsic'] is not None
        action = self._record_policy(output, state, prior_memory)
        self._step_environment(action.item())
        self.reward = max(min(self.reward, 1), -1)
        self._record_transition(output, state)
        if self.done:
            self.reset_memory()
        self.eps_len += 1
        return self

    def action_test(self):
        """Commit a greedy step without gradients, resetting when done on entry.

        If ``done`` is already true, zero hx/cx and clear feature memory before
        the forward. Commit returned state and choose the largest action
        probability, then step the environment. This path records no rollout
        tensors or terminal targets and does not clip reward. A newly terminal
        step is reset on the next call; callers reset the environment itself.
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
                self.reset_memory()
            output = self._forward_model(self.state.unsqueeze(0))
            self.memory_state = output['memory_state']
            self.hx, self.cx = output['hx'], output['cx']
            prob = F.softmax(output['action_logits'], dim=1)
            action = prob.cpu().numpy().argmax()
        self._step_environment(action)
        self.eps_len += 1
        return self

    def clear_actions(self):
        """Clear rollout buffers while preserving feature memory and hx/cx.

        Observation, episode flags and counters also remain unchanged. Trainers
        separately detach memory when beginning another rollout in the same
        episode, or reset it when the episode ends. Return this agent.
        """
        self.values = []
        self.values_intrinsic = []
        self.log_probs = []
        self.rewards = []
        self.entropies = []
        self.x_restoreds = []
        self.kls = []
        self.states = []
        self.next_states = []
        self.shared_states = []
        return self
