"""Shared log loading preserves legacy and complete-window plot data."""
from pathlib import Path
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import numpy as np
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphics_utils import plot_utils


class PlotDataTest(unittest.TestCase):
    def make_log(self, root, name, frames, rewards):
        path = Path(root, name)
        path.write_text('\n'.join(
            '2026-12-19 00:00:00,000 : Time 00h 00m 00s, episode reward {}, '
            'episode length 1, reward mean 0, frames_total {}'.format(reward, frame)
            for frame, reward in zip(frames, rewards)) + '\n')
        return path

    def test_legacy_grid_and_ready_wrapper_match_previous_calculation(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [self.make_log(folder, 'PongNoFrameskip-v4_log_' + str(i),
                                   np.arange(20) * 100 + i * 10, np.arange(20) - 10)
                     for i in range(2)]
            dfs = [plot_utils.get_log_df(str(path)) for path in paths]
            start = min(df.frames_total.iloc[0] for df in dfs)
            stop = min(df.frames_total.iloc[-1] for df in dfs)
            expected_grid = np.linspace(start, stop, 500)
            grid, mean, runs, _ = plot_utils.get_mean_interpolated_stats_df(
                folder + '/', min_frames_in_log_to_use_it=0, verbose=0)
            expected = np.array([interp1d(df.frames_total, df.reward_mean_10.fillna(-21),
                                          fill_value='extrapolate')(expected_grid) for df in dfs])
            np.testing.assert_array_equal(grid, expected_grid)
            np.testing.assert_allclose(runs, expected)
            np.testing.assert_allclose(mean, expected.mean(0))
            self.make_log(folder, 'PongNoFrameskip-v4_log_empty', [], [])
            ready_grid, ready_mean, ready_runs = plot_utils.get_available_interpolated_stats_df(folder)
            mask = expected_grid >= max(df.frames_total.iloc[0] for df in dfs)
            expected_nan = np.array([interp1d(df.frames_total, df.reward_mean_10,
                                              fill_value='extrapolate')(expected_grid) for df in dfs])
            np.testing.assert_array_equal(ready_grid, expected_grid[mask])
            np.testing.assert_allclose(ready_runs, expected_nan[:, mask], equal_nan=True)
            np.testing.assert_allclose(ready_mean, expected_nan[:, mask].mean(0), equal_nan=True)

    def test_complete_windows_duplicates_and_common_support(self):
        with tempfile.TemporaryDirectory() as folder:
            frames = list(np.arange(12) * 100) + [1100]
            rewards = list(range(13))
            a = self.make_log(folder, 'a', frames, rewards)
            b = self.make_log(folder, 'b', np.arange(12) * 100 + 50, range(12))
            grid, mean, runs, _ = plot_utils.get_observed_interpolated_stats_df([a, b])
            self.assertEqual(grid[0], 950)
            self.assertEqual(grid[-1], 1100)
            smooth_a = np.convolve(rewards, np.ones(10) / 10., mode='valid')
            expected_a = np.interp(grid, [900, 1000, 1100], smooth_a[[0, 1, 3]])
            expected_b = np.interp(grid, [950, 1050, 1150], [4.5, 5.5, 6.5])
            np.testing.assert_allclose(runs, [expected_a, expected_b])
            np.testing.assert_allclose(mean, np.mean([expected_a, expected_b], axis=0))
            with self.assertRaises(ValueError):
                plot_utils.get_observed_interpolated_stats_df([a, a])

    def test_ready_only_skips_missing_short_and_never_invalid_logs(self):
        with tempfile.TemporaryDirectory() as folder:
            short = self.make_log(folder, 'short', range(5), range(5))
            missing = Path(folder, 'missing')
            self.assertIsNone(plot_utils.get_observed_interpolated_stats_df([short, missing], ready_only=True))
            ready = self.make_log(folder, 'ready', range(12), range(12))
            result = plot_utils.get_observed_interpolated_stats_df([ready, short, missing], ready_only=True)
            self.assertEqual(len(result[2]), 1)
            invalid = self.make_log(folder, 'invalid', [2, 1], [0, 1])
            with self.assertRaises(ValueError):
                plot_utils.get_observed_interpolated_stats_df([invalid], ready_only=True)
            far = self.make_log(folder, 'far', np.arange(12) + 100, range(12))
            with self.assertRaises(plot_utils.NoCommonFrameRangeError):
                plot_utils.get_observed_interpolated_stats_df([ready, far])


if __name__ == '__main__':
    unittest.main()
