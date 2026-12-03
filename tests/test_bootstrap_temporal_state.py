import ast
import os
import sys
import unittest
from types import SimpleNamespace

import torch


sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import model


class _ActionSpace:
    n = 3


def _bootstrap_block():
    train_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'trainer', 'one_level.py')
    with open(train_path) as train_file:
        tree = ast.parse(train_file.read())
    bootstrap = next(
        node for node in ast.walk(tree) if isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Attribute)
        and node.test.operand.attr == 'done'
    )
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'bootstrap_model')
    return compile(ast.Module(body=[helper, bootstrap], type_ignores=[]), train_path, 'exec')


class BootstrapTemporalStateTest(unittest.TestCase):
    def _args(self, mode):
        return SimpleNamespace(
            monitor_s=False,
            use_rmsnorm=False,
            actor_input_mode=mode,
            critic_input_mode='shared',
            gamma_memory=0.99,
        )

    def _model(self, cls, mode):
        torch.manual_seed(7)
        return cls(4, _ActionSpace(), self._args(mode))

    @staticmethod
    def _snapshot(memory_state):
        return dict(memory_state)

    def _run_bootstrap(self, net, state, memory_state):
        player = SimpleNamespace(
            done=False,
            state=state.squeeze(0),
            hx=None,
            cx=None,
            model=net,
            shared_states=[],
            memory_state=memory_state,
        )
        exec(_bootstrap_block(), {'model': model, 'player': player, 'torch': torch})

    def test_bootstrap_restores_shared_diff_state(self):
        state0 = torch.randn(1, 4, 80, 80)
        state1 = torch.randn(1, 4, 80, 80)
        classes = (
            model.A3CRules2378OracleNoSplitSharedDiff,
            model.A3CRules2378OracleNoSplitSharedFutureDiff,
        )
        for cls in classes:
            for mode in ('concat', 'concat_memdiff', 'concat_memdiff_raw'):
                with self.subTest(cls=cls.__name__, mode=mode):
                    reference = self._model(cls, mode)
                    trial = self._model(cls, mode)
                    trial.load_state_dict(reference.state_dict())
                    reference_state = reference(state0, None, None)['memory_state']
                    reference_state = reference(state1, None, None, reference_state)['memory_state']
                    expected = reference(state1, None, None, reference_state)

                    memory_state = trial(state0, None, None)['memory_state']
                    memory_state = trial(state1, None, None, memory_state)['memory_state']
                    snapshot = self._snapshot(memory_state)
                    self._run_bootstrap(trial, state1, memory_state)
                    for name, previous in snapshot.items():
                        self.assertIs(memory_state[name], previous)

                    actual = trial(state1, None, None, memory_state)
                    for name in ('value', 'action_logits', 'oracle1_prediction'):
                        self.assertTrue(torch.equal(actual[name], expected[name]))

    def test_bootstrap_restores_state_after_forward_error(self):
        net = self._model(model.A3CRules2378OracleNoSplitSharedFutureDiff, 'concat_memdiff')
        state0 = torch.randn(1, 4, 80, 80)
        state1 = torch.randn(1, 4, 80, 80)
        memory_state = net(state0, None, None)['memory_state']
        memory_state = net(state1, None, None, memory_state)['memory_state']
        snapshot = self._snapshot(memory_state)

        def fail(actor_feat):
            raise RuntimeError('oracle failure')

        net._oracle_output = fail
        with self.assertRaises(RuntimeError):
            self._run_bootstrap(net, state1, memory_state)
        for name, previous in snapshot.items():
            self.assertIs(memory_state[name], previous)


if __name__ == '__main__':
    unittest.main()
