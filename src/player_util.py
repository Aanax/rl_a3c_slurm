"""Expose the canonical TwoLevel Agent through the existing import path.

Agent-owned histories are committed once per real observation, detached at
rollout boundaries and reset after terminal target capture. The implementation
and option-boundary probes live in agent/two_level.py and agent/base.py.
"""
from agent import TwoLevelAgent as Agent
