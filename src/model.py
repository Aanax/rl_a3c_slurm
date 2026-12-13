"""Expose the canonical active TwoLevel model through the existing import path.

The implementation and explicit nine-field recurrent state live in models/.
The old flat-memory forward API and old Memory class are not compatibility
contracts; checkpoints must match this canonical model and load strictly.
"""
from models import A3CRules2378OracleTwoLevel
