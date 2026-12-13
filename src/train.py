"""Public process target for the canonical one- and two-level trainers.

The six-argument multiprocessing API is unchanged. The implementation is split
by responsibility rather than duplicated here:

1. trainer/base.py synchronizes local/shared parameters and collects a rollout.
2. trainer/one_level.py prepares single-level tails; trainer/two_level.py fixes
   the last option for its uncommitted bootstrap. Terminal tails remain zero.
   agent/two_level.py stores finished-option plugs for the hierarchical route.
3. loss/one_level.py computes the single-level objective. loss/two_level.py
   walks its rollout backward: option-specific level-one
   external/intrinsic returns, batch-wide level-two returns, both oracle targets
   and intrinsic-advantage actor losses. Its detailed formula comments live there.
4. BaseTrainer zeros gradients in place, runs backward, transfers gradients and
   steps the optimizer. Feature histories persist across batches, but their graphs
   are detached after each update; only terminal transitions reset history.
5. The common loop writes monitoring/checkpoints, clears rollout buffers and
   advances the strict-greater-than stop counter. Canonical loss CSV additionally
   includes its inherited kld_loss column (zero for TwoLevel).

No second model, Agent, reverse-loss loop or memory algorithm is kept in this
facade. Existing old master checkpoints are not silently remapped.
"""
from trainer.two_level import train as _train_two_level
from trainer.one_level import train as _train_one_level


def train(rank, args, shared_model, optimizer, env_conf, frames_total):
    """Select the collector/loss family without changing the process API."""
    train_worker = (
        _train_two_level if getattr(shared_model, 'is_oracle_two_level', False)
        else _train_one_level
    )
    return train_worker(
        rank, args, shared_model, optimizer, env_conf, frames_total,
    )
