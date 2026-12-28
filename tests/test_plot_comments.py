"""Optional plot footers and horizontal grids, including shared axes."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphics_utils import plot_utils


class PlotCommentsTest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def assert_footer_fits(self, fig, axes):
        fig.canvas.draw()
        footers = [text for text in fig.texts if text.get_gid() == "plot-utils-comment"]
        self.assertEqual(len(footers), 1)
        footer = footers[0]
        self.assertEqual(footer.get_ha(), "left")
        box = footer.get_window_extent()
        self.assertGreaterEqual(box.x0, fig.bbox.x0)
        self.assertGreaterEqual(box.y0, fig.bbox.y0)
        self.assertLessEqual(box.x1, fig.bbox.x1)
        for ax in axes:
            if ax.get_xlabel():
                self.assertLess(box.y1, ax.xaxis.label.get_window_extent().y0)
        fig.savefig(io.BytesIO(), format="png")

    def test_all_drawing_functions_update_one_multiline_footer(self):
        x = np.arange(3)
        mean = np.array([0., 1., 2.])
        runs = [mean - 1, mean + 1]
        df = pd.DataFrame({"frames_total": x, "reward_mean_10": mean})
        calls = [
            lambda ax, **kw: plot_utils.draw_mean_and_runs(df, [df], ax=ax, **kw),
            lambda ax, **kw: plot_utils.draw_mean_with_std(mean, runs, x, ax=ax, **kw),
            lambda ax, **kw: plot_utils.draw_meanIntep_and_runs(mean, runs, x, ax=ax, **kw),
            lambda ax, **kw: plot_utils.draw_meanIntep_with_colored_runs(mean, runs, x, ax=ax, **kw),
        ]
        names = ("draw_mean_and_runs", "draw_mean_with_std", "draw_meanIntep_and_runs",
                 "draw_meanIntep_with_colored_runs")
        for name, call in zip(names, calls):
            with self.subTest(function=name):
                fig, ax = plt.subplots(figsize=(8, 5))
                self.assertIs(call(ax, comment="Первая строка\nВторая строка",
                                   horizontal_grid=True), ax)
                self.assertIs(call(ax, comment="Новый текст\nВторая строка"), ax)
                self.assertIs(call(ax, horizontal_grid=True), ax)
                self.assert_footer_fits(fig, [ax])
                self.assertEqual(fig.texts[0].get_text(), "Новый текст\nВторая строка")
                self.assertTrue(all(line.get_visible() for line in ax.get_ygridlines()))
                self.assertFalse(any(line.get_visible() for line in ax.get_xgridlines()))

    def test_default_and_grid_only_leave_layout_unchanged(self):
        fig, ax = plt.subplots()
        position = ax.get_position().bounds
        mean = np.array([0., 1.])
        plot_utils.draw_mean_with_std(mean, [mean], np.arange(2), ax=ax)
        self.assertEqual(fig.texts, [])
        self.assertEqual(ax.get_position().bounds, position)
        self.assertFalse(any(line.get_visible() for line in ax.get_ygridlines()))
        ax.xaxis.grid(True)
        plot_utils.draw_mean_with_std(mean, [mean], np.arange(2), ax=ax, horizontal_grid=True)
        self.assertEqual(ax.get_position().bounds, position)
        self.assertEqual(fig.texts, [])
        self.assertFalse(any(line.get_visible() for line in ax.get_xgridlines()))
        self.assertTrue(all(line.get_visible() for line in ax.get_ygridlines()))
        self.assertTrue(ax.get_axisbelow())

    def test_dataframe_overlay_preserves_grid_and_rendering(self):
        mean = pd.DataFrame({"frames_total": [100, 200, 300],
                             "reward_mean_10": [-20., -10., 5.]})
        run = mean.assign(reward_mean_10=[-21., -12., 3.])
        ax = plot_utils.draw_mean_and_runs(mean, [run], 2, "blue", .3,
                                          label="Первый", horizontal_grid=True)
        fig = ax.figure
        np.testing.assert_array_equal(fig.get_size_inches(), [20., 10.])
        plt.figure()
        returned = plot_utils.draw_mean_and_runs(mean, [run], 2, "green", .4,
                                                ax, "Второй")
        self.assertIs(returned, ax)
        self.assertEqual(len(ax.lines), 4)
        for line in ax.lines:
            np.testing.assert_array_equal(line.get_xdata(), [100, 200])
            self.assertEqual(line.get_linewidth(), 4)
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [-20., -10.])
        np.testing.assert_array_equal(ax.lines[1].get_ydata(), [-21., -12.])
        self.assertEqual(ax.lines[0].get_color(), "blue")
        self.assertEqual(ax.lines[2].get_color(), "green")
        self.assertEqual(ax.lines[1].get_alpha(), .3)
        self.assertEqual(ax.lines[3].get_alpha(), .4)
        self.assertEqual(ax.lines[2].get_label(), "Второй")
        self.assertEqual(ax.lines[3].get_label(), "_nolegend_")
        self.assertIsNone(ax.get_legend())
        self.assertEqual(ax.get_xlabel(), "frames_total")
        self.assertEqual(ax.get_ylabel(), "mean_reward_10")
        self.assertEqual(ax.xaxis.label.get_fontsize(), 22)
        self.assertTrue(all(tick.get_fontsize() == 20 for tick in ax.get_xticklabels()))
        self.assertTrue(all(line.get_visible() for line in ax.get_ygridlines()))
        self.assertFalse(any(line.get_visible() for line in ax.get_xgridlines()))

    def test_monitor_returns_and_footers(self):
        losses = {0: pd.DataFrame({"batch_num": [1, 2], "policy_loss": [2., 1.],
                                    "value_loss": [3., 2.]})}
        cosines = {0: pd.DataFrame({"batch_num": [1, 1], "step_idx": [0, 1],
                                     "cosine_const": [.1, .2]})}
        for loader, values, plot in (
                ("load_monitor_losses", losses, plot_utils.plot_monitor_losses),
                ("load_monitor_cosines", cosines, plot_utils.plot_monitor_cosines)):
            with self.subTest(plot=plot.__name__), patch.object(plot_utils, loader, return_value=values):
                fig, axes = plot("unused", figsize=(8, 6),
                                 comment="Примечание\nДве строки", horizontal_grid=True)
                axes = np.asarray(axes).reshape(-1)
                self.assert_footer_fits(fig, axes)
                for ax in axes:
                    self.assertTrue(all(line.get_visible() for line in ax.get_ygridlines()))
                    self.assertFalse(any(line.get_visible() for line in ax.get_xgridlines()))


if __name__ == "__main__":
    unittest.main()
