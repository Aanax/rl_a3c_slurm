import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graphics_utils.plot_utils import get_mean_interpolated_stats_df


class MeanInterpolatedStatsTest(unittest.TestCase):
    def test_log_prefix_excludes_legacy_log(self):
        def rows(reward):
            return '\n'.join((
                f'2026-10-02 00:00:00,000 : Time 00h 00m 01s, episode reward {reward}, episode length 100, reward mean {reward:.4f}, frames_total 2000000',
                f'2026-10-02 00:00:01,000 : Time 00h 00m 02s, episode reward {reward}, episode length 100, reward mean {reward:.4f}, frames_total 2000032',
            ))

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'PongNoFrameskip-v4_log_1').write_text(rows(1))
            (folder / 'PongNoFrameskip-v4_log_2').write_text(rows(3))
            (folder / 'job_5457447.log').write_text(rows(99))

            _, default_mean, default_runs, _ = get_mean_interpolated_stats_df(
                f'{folder}/',
                target_value='episode_reward',
                verbose=0,
                min_frames_in_log_to_use_it=2_000_000,
            )
            _, prefixed_mean, prefixed_runs, _ = get_mean_interpolated_stats_df(
                f'{folder}/',
                target_value='episode_reward',
                verbose=0,
                min_frames_in_log_to_use_it=2_000_000,
                log_prefix='PongNoFrameskip-v4_log_',
            )

        self.assertEqual(len(default_runs), 3)
        self.assertAlmostEqual(default_mean[0], 103 / 3)
        self.assertEqual(len(prefixed_runs), 2)
        self.assertEqual(prefixed_mean[0], 2)


if __name__ == '__main__':
    unittest.main()
