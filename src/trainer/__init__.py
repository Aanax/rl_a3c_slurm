"""Canonical trainer lifecycle and level-specific loss preparation.

The public train.py process target selects OneLevelTrainer or TwoLevelTrainer
from the shared model. main.py accepts the requested FutureShared OneLevel
study and TwoLevel, without enabling every exported variant as a CLI choice.
"""
from .base import BaseTrainer
from .one_level import OneLevelTrainer
from .two_level import TwoLevelTrainer
