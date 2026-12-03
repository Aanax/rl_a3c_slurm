"""Public training dispatcher for supported and legacy model families."""
import model
from trainer.legacy import train as _train_legacy_hierarchy


def train(rank, args, shared_model, optimizer, env_conf, frames_total):
    two_level_type = getattr(model, 'A3CRules2378OracleTwoLevel', None)
    if two_level_type is not None and isinstance(shared_model, two_level_type):
        from trainer.two_level import train as train_two_level
        return train_two_level(rank, args, shared_model, optimizer, env_conf, frames_total)
    if isinstance(shared_model, (model.Hierarchial, model.Hierarchial_memory, model.Hierarchial_memory_memrelu)):
        return _train_legacy_hierarchy(rank, args, shared_model, optimizer, env_conf, frames_total)
    from trainer.one_level import train as train_one_level
    return train_one_level(rank, args, shared_model, optimizer, env_conf, frames_total)
