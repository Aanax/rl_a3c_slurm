"""Extend common rollout collection with one-level shared-feature targets.

Raw observation pairs remain in the base buffers. Future-shared-difference
models additionally supply a detached latent transition sequence for the oracle
loss; its terminal successor is encoded from the actual environment frame.
"""

from .base import BaseAgent


class OneLevelAgent(BaseAgent):
    """Collect named outputs and optional detached shared-feature targets.

    Besides BaseAgent's required keys, future-target models return
    ``shared_state`` with shape ``[1, 64, 4, 4]`` for the supported Atari
    encoder. Ordinary oracle and no-oracle models omit that key. This agent
    does not add a second policy or change recurrent-state ownership.
    """

    def _record_transition(self, output, current_state):
        """Record detached shared targets, encoding a terminal successor once.

        The terminal target is collected before BaseAgent clears feature memory.
        With ``shared_state`` present, append s_t for every training step. On a
        terminal step append ``terminal_next_shared`` of the returned frame,
        giving T+1 targets for T transitions. On a nonterminal rollout the
        trainer supplies that final target through a bootstrap probe instead.
        Without this optional key, only the base transition buffers are filled.
        """
        super()._record_transition(output, current_state)
        shared = output.get('shared_state')
        if shared is not None:
            self.shared_states.append(shared.detach())
            if self.done:
                self.shared_states.append(self.model.terminal_next_shared(self.state.unsqueeze(0)))
