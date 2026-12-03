from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import model
import train


class TrainDispatchTest(unittest.TestCase):
    def test_one_level_model_uses_dedicated_trainer(self):
        args = SimpleNamespace(gpu_ids=[-1], seed=1, hidden_size=1, env='synthetic')
        for model_type in (
            model.A3CRules2378,
            model.A3CRules2378Oracle,
            model.A3CRules2378OracleIntrinsicCritic,
            model.A3CRules2378OracleNoSplitSharedFutureDiff,
            model.A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic,
            model.A3CRules2378NoOracleNoSplitShared,
            model.A3CRules2378NoOracleNoSplitSharedDiff,
        ):
            with self.subTest(model=model_type.__name__):
                shared_model = Mock(spec=model_type)
                arguments = (0, args, shared_model, object(), {}, SimpleNamespace(value=0))

                def dedicated(*received):
                    self.assertEqual(received, arguments)
                    return 'one-level'

                with patch.dict(sys.modules, {'trainer.one_level': SimpleNamespace(train=dedicated)}):
                    with patch.object(train, '_train_legacy_hierarchy', side_effect=AssertionError('one-level bypassed dedicated trainer')):
                        self.assertEqual(train.train(*arguments), 'one-level')

    def test_oracle_two_level_keeps_its_own_trainer(self):
        arguments = (0, object(), Mock(spec=model.A3CRules2378OracleTwoLevel), object(), {}, object())

        def dedicated(*received):
            self.assertEqual(received, arguments)
            return 'two-level'

        with patch.dict(sys.modules, {'trainer.two_level': SimpleNamespace(train=dedicated)}):
            with patch.object(train, '_train_legacy_hierarchy', side_effect=AssertionError('oracle used legacy trainer')):
                self.assertEqual(train.train(*arguments), 'two-level')

    def test_all_legacy_hierarchy_classes_keep_the_existing_trainer(self):
        for model_type in (model.Hierarchial, model.Hierarchial_memory, model.Hierarchial_memory_memrelu):
            with self.subTest(model=model_type.__name__):
                arguments = (0, object(), Mock(spec=model_type), object(), {}, object())

                def legacy(*received):
                    self.assertEqual(received, arguments)
                    return 'legacy'

                with patch.object(train, '_train_legacy_hierarchy', legacy):
                    self.assertEqual(train.train(*arguments), 'legacy')

    def test_one_level_does_not_require_optional_oracle_hierarchy_class(self):
        arguments = (0, object(), Mock(spec=model.A3CRules2378), object(), {}, object())

        def dedicated(*received):
            self.assertEqual(received, arguments)
            return 'one-level'

        with patch.dict(model.__dict__):
            model.__dict__.pop('A3CRules2378OracleTwoLevel', None)
            with patch.dict(sys.modules, {'trainer.one_level': SimpleNamespace(train=dedicated)}):
                self.assertEqual(train.train(*arguments), 'one-level')


if __name__ == '__main__':
    unittest.main()
