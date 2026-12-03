"""Expose rollout collectors for named outputs and historical tuple outputs.

BaseAgent owns common buffers and explicit feature memory. OneLevelAgent adds
shared-feature targets; TwoLevelAgent adds option policies and boundary probes.
LegacyAgent preserves the old tuple collector and model-owned memory behavior.
Choose the concrete collector from an instantiated model before collecting a
rollout; selecting a class does not construct a model or migrate its state.
"""

from .legacy import Agent as LegacyAgent, model_module
from .base import BaseAgent
from .one_level import OneLevelAgent
from .two_level import TwoLevelAgent


def agent_class_for_model(known_model):
    """Choose the collector class for an already constructed model.

    The oracle-two-level capability takes precedence. Historical hierarchy
    instances use LegacyAgent; all other instances use OneLevelAgent. Return a
    class, leaving constructor arguments and the model's lifecycle to callers.
    """
    if getattr(known_model, 'is_oracle_two_level', False):
        return TwoLevelAgent
    if isinstance(known_model, (model_module.Hierarchial, model_module.Hierarchial_memory,
                                model_module.Hierarchial_memory_memrelu)):
        return LegacyAgent
    return OneLevelAgent
