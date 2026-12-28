"""Recorded option heads and true policy probabilities in standard panels."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import draw_eval_gifs as drawing


def fixture(count=40):
    options = (np.arange(count) % 2).reshape(-1, 1)
    external = np.column_stack([np.arange(count), np.arange(count) + 10.]).astype(float)
    intrinsic = external + 2.
    return {'frames': np.zeros((count, 1, 80, 80)), 'option': options,
            'Q_ext': np.tile([0., np.log(3.)], (count, 1)),
            'Vs_options': external, 'Vs_intrinsic_options': intrinsic,
            'Vs': np.take_along_axis(external, options, axis=1),
            'Vs_intrinsic': np.take_along_axis(intrinsic, options, axis=1),
            'Vs2': np.arange(count).reshape(-1, 1) * .1,
            'Vs_intrinsic2': np.arange(count).reshape(-1, 1) * .2}


class OptionCriticDrawingTest(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_new_and_legacy_panels_and_loader(self):
        data = fixture()
        panels = drawing._critic_values_dict(data)
        self.assertEqual(list(panels), ['intrinsic L1', 'external L1', 'L2 critics',
                                       'option probabilities', 'option'])
        np.testing.assert_allclose(panels['option probabilities']['value'],
                                   np.tile([.25, .75], (40, 1)))
        np.testing.assert_array_equal(panels['external L1']['value'], data['Vs_options'])
        self.assertEqual(panels['L2 critics']['value'].shape, (40, 2))
        with tempfile.TemporaryDirectory() as folder:
            for key in ('Vs_options', 'Vs_intrinsic_options'):
                np.save(Path(folder, 'eval_' + key + '.npy'), data[key])
            loaded = drawing.load_eval_data(folder, folder)
            for key in ('Vs_options', 'Vs_intrinsic_options'):
                np.testing.assert_array_equal(loaded[key], data[key])
        legacy = {key: value for key, value in data.items() if not key.endswith('_options')}
        self.assertEqual(list(drawing._critic_values_dict(legacy)), ['intrinsic', 'external', 'option'])

    def test_invalid_selected_values_and_options_are_rejected(self):
        data = fixture()
        for changed in (dict(data, Vs=data['Vs'] + 1),
                        dict(data, option=np.full((40, 1), 2)),
                        dict(data, Q_ext=np.full((40, 2), np.nan)),
                        dict(data, frames=data['frames'][:-1])):
            with self.assertRaises(ValueError):
                drawing._critic_values_dict(changed)

    def test_last_frame_highlights_actual_option_at_global_index(self):
        data = fixture()
        panels = drawing._critic_values_dict(data)
        actual_plot = drawing._plot_panel
        checked = []

        def inspect_panel(ax, window, config):
            actual_plot(ax, window, config)
            if 'active_options' in config:
                self.assertEqual(config['current_index'], 17)
                option = int(data['option'][-1, 0])
                np.testing.assert_allclose(ax.collections[-1].get_offsets(),
                                           [[17, window[-1, option]]])
                self.assertNotEqual(ax.lines[0].get_color(), ax.lines[1].get_color())
                checked.append(True)

        with patch.object(drawing, '_plot_panel', side_effect=inspect_panel):
            frames = drawing.draw_frames_with_info(panels, data['frames'], 'QA',
                                                   start_idx=39, stop_idx=40, WINDOWSIZE=34)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(checked), 3)


if __name__ == '__main__':
    unittest.main()
