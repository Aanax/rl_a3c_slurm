"""Experiment-backed canonical variants for one- and two-level paths.

Internal bases, encoders and mixins are retained in their owning modules.
Only the documented launch variants are advertised for model_type; the
private future-target capability is exposed for the loss isinstance check.
The flat model.py exports this package's TwoLevel class instead of another core.
"""
from .one_level import (
    A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic,
    A3CRules2378NoOracleNoSplitSharedDiff,
    A3CRules2378NoOracleNoSplitShared,
    _FutureSharedDiffTargetMixin,
)
from .two_level import (
    A3CRules2378OracleTwoLevel,
    A3CRules2378OracleTwoLevelNonCompositeCritics,
    A3CRules2378OracleTwoLevelNonCompositeCriticsL1,
)

__all__ = [
    "A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic",
    "A3CRules2378NoOracleNoSplitSharedDiff",
    "A3CRules2378NoOracleNoSplitShared",
    "A3CRules2378OracleTwoLevel",
    "A3CRules2378OracleTwoLevelNonCompositeCritics",
    "A3CRules2378OracleTwoLevelNonCompositeCriticsL1",
]
