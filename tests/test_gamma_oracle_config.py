import configparser
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class GammaOracleConfigTest(unittest.TestCase):
    def _parse_path(self, path):
        with patch.object(sys, 'argv', ['main.py', str(path), '1']):
            return runpy.run_path(str(ROOT / 'src/main.py'), run_name='config_preflight')['args']

    def _parse(self, values):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'run.ini'
            path.write_text('[DEFAULT]\n' + values)
            return self._parse_path(path)

    def test_default_and_explicit_canonical_discount(self):
        for values, expected in (('', 0.0), ('gamma_oracle=0.8\n', 0.8)):
            with self.subTest(values=values):
                args = self._parse('gamma=0.75\n' + values)
                self.assertEqual(args.gamma_oracle, expected)
                self.assertEqual(args.gamma_oracle2, 0.75)
                self.assertFalse(hasattr(args, 'gamma_restoration'))

    def test_existing_nonzero_and_two_level_discounts_are_preserved(self):
        cases = (
            ('oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p8_restoration_0p8_20261025', 0.8, 0.9),
            ('oracle_shared_future_intrinsic_memdiff_both_1worker_gamma_0p9_memory_0p9_restoration_0p9_20261025', 0.9, 0.9),
            ('oracle_two_level_h8_h64_n2', 0.0, 0.75),
            ('oracle_two_level_h8_h64_go2g1_n2', 0.0, 0.875),
        )
        for name, oracle, oracle2 in cases:
            with self.subTest(config=name):
                args = self._parse_path(ROOT / 'configs' / f'run_config_{name}.ini')
                self.assertEqual(args.gamma_oracle, oracle)
                self.assertEqual(args.gamma_oracle2, oracle2)

    def test_configs_parse_without_duplicate_or_legacy_keys(self):
        for path in sorted((ROOT / 'configs').glob('*.ini')):
            with self.subTest(config=path.name):
                config = configparser.ConfigParser()
                config.read(str(path))
                self.assertNotIn('gamma_restoration', config.defaults())


if __name__ == '__main__':
    unittest.main()
