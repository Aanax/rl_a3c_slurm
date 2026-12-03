import os
import sys
import unittest

import torch


sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import model


class _Memory(model._SharedFeatureDiffMixin):
    def __init__(self, gamma):
        self.gamma_memory = gamma


def _features(requires_grad=False):
    return [
        torch.tensor(values, dtype=torch.float64, requires_grad=requires_grad)
        for values in ([1., -2., 3.], [4., 1., -1.], [-3., 5., 2.],
                       [2., -4., 6.], [7., 3., -5.])
    ]


def _reference(features, gamma):
    outputs = []
    for index, shared in enumerate(features):
        if index == 0:
            outputs.append((torch.zeros_like(shared), torch.zeros_like(shared)))
        else:
            weights = [gamma ** (index - 1 - j) for j in range(index)]
            history = sum(weight * features[j] for j, weight in enumerate(weights))
            outputs.append((shared - history / sum(weights),
                            shared - (1. - gamma) * history))
    return outputs


class MemoryDiffsTest(unittest.TestCase):
    def test_outputs_and_recurrent_weights_match_weighted_history(self):
        for gamma in (0., .5, .99, 1.):
            with self.subTest(gamma=gamma):
                memory = _Memory(gamma)
                state = {}
                features = _features()
                for index, (shared, expected) in enumerate(
                        zip(features, _reference(features, gamma))):
                    normalized, raw, next_state = memory._memory_diffs(shared, state)
                    self.assertIsNot(next_state, state)
                    state = next_state
                    actual = (normalized, raw)
                    for result, reference in zip(actual, expected):
                        self.assertTrue(torch.allclose(result, reference, rtol=1e-12, atol=1e-12))
                    self.assertAlmostEqual(state['memdiff_w'],
                                           sum(gamma ** j for j in range(index + 1)))
                    self.assertAlmostEqual(state['memdiff_w_prev'],
                                           sum(gamma ** j for j in range(index)) if index else 1.)
                    self.assertEqual(state['memdiff_count'], index + 1)

    def test_gradients_match_explicit_weighted_history(self):
        for gamma in (0., .5, .99, 1.):
            with self.subTest(gamma=gamma):
                features = _features(requires_grad=True)
                reference_features = [feature.detach().clone().requires_grad_()
                                      for feature in features]
                memory = _Memory(gamma)
                state = {}
                actual = []
                for shared in features:
                    normalized, raw, state = memory._memory_diffs(shared, state)
                    actual.append((normalized, raw))
                expected = _reference(reference_features, gamma)
                actual_loss = sum(normalized.pow(2).sum() + .3 * raw.pow(2).sum()
                                  for normalized, raw in actual)
                expected_loss = sum(normalized.pow(2).sum() + .3 * raw.pow(2).sum()
                                    for normalized, raw in expected)
                actual_gradients = torch.autograd.grad(actual_loss, features)
                expected_gradients = torch.autograd.grad(expected_loss, reference_features)
                for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
                    self.assertTrue(torch.allclose(actual_gradient, expected_gradient,
                                                   rtol=1e-12, atol=1e-12))


if __name__ == '__main__':
    unittest.main()
