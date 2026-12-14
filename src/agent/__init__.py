"""Canonical named-output Agents for the models namespace.

The active training/test entry points select OneLevelAgent or TwoLevelAgent
from the shared model's capability, keeping each collector's buffers separate.
The selector returns a class without constructing or migrating model state.
"""
from .base import BaseAgent
from .one_level import OneLevelAgent
from .two_level import TwoLevelAgent


def agent_class_for_model(known_model):
    """Select a named-output collector for a model from the models package.

    Two-level capability selects TwoLevelAgent; single-level variants use
    OneLevelAgent. No adapter for the removed flat-memory API is provided.
    """
    if getattr(known_model, 'is_oracle_two_level', False):
        return TwoLevelAgent
    return OneLevelAgent
