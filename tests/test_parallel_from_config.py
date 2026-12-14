"""Bounded launcher checks; all scheduler submissions use a PATH mock."""
import configparser
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


HELPER = Path(__file__).resolve().parents[1] / 'slurm_scripts/parallel_from_config.py'


class ParallelFromConfigTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(HELPER.is_file(), str(HELPER))
        self.temporary = tempfile.TemporaryDirectory(prefix="rl a3c's launcher ")
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.base = self.folder / "base's directory"
        self.runs_root = self.base / 'experiment snapshots'
        self.logs_root = self.folder / "different project's log archive"
        self.root = self.runs_root / 'launcher_fixture'
        for relative in ('configs', 'src', 'slurm_scripts/our'):
            (self.root / relative).mkdir(parents=True, exist_ok=True)
        (self.root / 'src/main.py').write_text('import sys\nsys.exit(23)\n')
        (self.root / 'configs/envs_config.json').write_text('{}\n')
        self.config_path = self.root / 'configs' / "run config's fixture.ini"
        self.config = configparser.ConfigParser()
        self.config['DEFAULT'] = dict(experiment_name='launcher_fixture',
                                      env='PongNoFrameskip-v4', gpu_ids='-1')
        self.config['slurm'] = dict(partition='fixture_cpu', time='00:05:00',
                                    cpus_per_task='2')
        self.write_config()
        self.fake_bin = self.folder / 'mock_bin'
        self.fake_bin.mkdir()
        (self.fake_bin / 'bash').symlink_to(shutil.which('bash'))
        (self.fake_bin / 'python').symlink_to(sys.executable)
        (self.fake_bin / 'python3').symlink_to(sys.executable)
        self.conda_root = self.folder / "Conda's installation with spaces"
        (self.conda_root / 'bin').mkdir(parents=True)
        self.activation_log = self.folder / 'activated_environment.txt'
        (self.conda_root / 'bin/activate').write_text(
            'export PATH=' + shlex.quote(str(self.fake_bin)) + ':"$PATH"\n'
            'printf "%s\\n" "$1" > ' + shlex.quote(str(self.activation_log)) + '\n'
        )
        self.calls = self.folder / 'sbatch_calls.jsonl'
        self.count = self.folder / 'sbatch_count'
        fake_sbatch = self.fake_bin / 'sbatch'
        fake_sbatch.write_text(
            '#!' + sys.executable + '\n'
            'import json, os, pathlib, sys\n'
            'counter = pathlib.Path(os.environ["MOCK_SBATCH_COUNT"])\n'
            'index = int(counter.read_text()) + 1 if counter.exists() else 1\n'
            'counter.write_text(str(index))\n'
            'with open(os.environ["MOCK_SBATCH_CALLS"], "a") as stream:\n'
            '    stream.write(json.dumps(sys.argv[1:]) + "\\n")\n'
            'if index == int(os.environ.get("MOCK_SBATCH_FAIL_ON", "0")):\n'
            '    print("synthetic sbatch failure", file=sys.stderr)\n'
            '    sys.exit(42)\n'
            'reply = os.environ.get("MOCK_SBATCH_REPLY", "valid")\n'
            'if reply == "empty":\n'
            '    sys.exit(0)\n'
            'if reply == "malformed":\n'
            '    print("not-a-job-id")\n'
            '    sys.exit(0)\n'
            'print(str(8100 + index) + ";fixturecluster")\n'
        )
        fake_sbatch.chmod(0o755)
        self.environment = dict(os.environ, PATH=str(self.fake_bin),
                                MOCK_SBATCH_COUNT=str(self.count), MOCK_SBATCH_CALLS=str(self.calls))
        self.generated = self.root / 'slurm_scripts/our/run_from_config_launcher_fixture.sh'
        self.receipt = self.root / 'run_ids_launcher_fixture.txt'
        self.canonical = self.logs_root / 'launcher_fixture'

    def write_config(self):
        with self.config_path.open('w') as stream:
            self.config.write(stream)

    def run_helper(self, *options, config_path=None, include_conda_root=True,
                   include_output_roots=True):
        command = [sys.executable, str(HELPER), str(config_path or self.config_path), *options]
        if include_conda_root and '--conda-root' not in options:
            command.extend(['--conda-root', str(self.conda_root)])
        if include_output_roots:
            for flag, path in (('--runs-root', self.runs_root), ('--logs-root', self.logs_root)):
                if flag not in options:
                    command.extend([flag, str(path)])
        return subprocess.run(
            command,
            env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True,
        )

    def recorded_calls(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def test_default_generates_exactly_one_shell_safe_script(self):
        before = {path.relative_to(self.root) for path in self.root.rglob('*')}
        result = self.run_helper('--env', 'goarl_old', '--runs', '3')
        self.assertEqual(result.returncode, 0, result.stderr)
        after = {path.relative_to(self.root) for path in self.root.rglob('*')}
        self.assertEqual(after - before, {self.generated.relative_to(self.root)})
        self.assertEqual(self.recorded_calls(), [])
        syntax = subprocess.run(['bash', '-n', str(self.generated)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

    def test_conda_installation_is_an_external_runtime_argument(self):
        conda_root = self.folder / "Absent Conda's installation with spaces"
        result = self.run_helper('--conda-root', str(conda_root),
                                 '--env', 'goarl_old', '--runs', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        script = self.generated.read_text()
        self.assertIn('conda_root=$3', script)
        self.assertIn('source "$conda_root/bin/activate" "$conda_env"', script)
        self.assertNotIn(str(conda_root), script)
        self.assertNotIn('/s/ls4/users/dartl0l/anaconda', script)
        repeated = self.run_helper('--conda-root', str(self.conda_root),
                                   '--env', 'another_env', '--runs', '1')
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(self.generated.read_text(), script)

    def test_canonical_logs_use_the_explicit_roots(self):
        logs_root = self.folder / "another project's aggregated logs"
        result = self.run_helper('--runs-root', str(self.root.parent),
                                 '--logs-root', str(logs_root),
                                 '--env', 'goarl_old', '--runs', '1', '--submit')
        self.assertEqual(result.returncode, 0, result.stderr)
        reward_log = logs_root / 'launcher_fixture/PongNoFrameskip-v4_log_1'
        self.assertTrue(reward_log.is_symlink())
        expected_log = self.root / 'run_workdirs/1/logs/launcher_fixture/PongNoFrameskip-v4_log_1'
        self.assertEqual(reward_log.resolve(), expected_log)
        self.assertFalse(self.canonical.exists())

    def test_requires_absolute_printable_output_roots(self):
        options = ('--env', 'goarl_old', '--runs', '1')
        incomplete = ((), ('--runs-root', str(self.runs_root)),
                      ('--logs-root', str(self.logs_root)))
        for roots in incomplete:
            with self.subTest(roots=roots):
                result = self.run_helper(*options, *roots, include_output_roots=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.generated.exists())
                self.assertEqual(self.recorded_calls(), [])
        for flag in ('--runs-root', '--logs-root'):
            for invalid in ('', 'relative/root', '/invalid\nroot'):
                with self.subTest(flag=flag, invalid=invalid):
                    result = self.run_helper(*options, flag, invalid)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(self.generated.exists())
                    self.assertEqual(self.recorded_calls(), [])

    def test_generation_does_not_create_or_embed_output_roots(self):
        runs_root = self.folder / "unavailable snapshots' parent"
        logs_root = self.folder / "unavailable project's logs"
        result = self.run_helper('--runs-root', str(runs_root),
                                 '--logs-root', str(logs_root),
                                 '--env', 'goarl_old', '--runs', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        content = self.generated.read_bytes()
        self.assertFalse(runs_root.exists())
        self.assertFalse(logs_root.exists())
        self.assertNotIn(str(runs_root), content.decode())
        self.assertNotIn(str(logs_root), content.decode())
        repeated = self.run_helper('--env', 'goarl_old', '--runs', '1')
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(self.generated.read_bytes(), content)

    def test_declared_snapshot_root_rejects_mismatches_and_symlink_escape(self):
        alias = self.folder / 'declared snapshots'
        alias.mkdir()
        (alias / 'launcher_fixture').symlink_to(self.root, target_is_directory=True)
        cases = (
            (self.folder / 'wrong snapshots', self.config_path),
            (alias, alias / 'launcher_fixture/configs' / self.config_path.name),
        )
        for runs_root, config_path in cases:
            with self.subTest(runs_root=str(runs_root)):
                result = self.run_helper('--runs-root', str(runs_root),
                                         '--env', 'goarl_old', '--runs', '1', '--submit',
                                         config_path=config_path)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('<runs-root>/<experiment_name>', result.stderr)
                self.assertFalse(self.generated.exists())
                self.assertFalse(self.receipt.exists())
                self.assertFalse((self.root / 'run_workdirs').exists())
                self.assertFalse(self.canonical.exists())
                self.assertEqual(self.recorded_calls(), [])

    def test_canonical_logs_cannot_overlap_other_runtime_paths(self):
        for logs_root in (self.root / 'run_workdirs', self.receipt):
            with self.subTest(logs_root=str(logs_root)):
                result = self.run_helper('--logs-root', str(logs_root),
                                         '--env', 'goarl_old', '--runs', '1', '--submit')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('separate from runtime paths', result.stderr)
                self.assertFalse(self.generated.exists())
                self.assertFalse(self.receipt.exists())
                self.assertFalse((self.root / 'run_workdirs').exists())
                self.assertEqual(self.recorded_calls(), [])

    def test_requires_an_absolute_printable_conda_installation_prefix(self):
        options = ('--env', 'goarl_old', '--runs', '1')
        missing = self.run_helper(*options, include_conda_root=False)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('--conda-root', missing.stderr)
        for conda_root in ('', 'relative/conda', '/invalid\nconda'):
            with self.subTest(conda_root=conda_root):
                result = self.run_helper(*options, '--conda-root', conda_root)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.generated.exists())
                self.assertEqual(self.recorded_calls(), [])

    def test_submission_requires_activation_before_creating_outputs(self):
        for conda_root in (self.folder / 'missing Conda', self.conda_root):
            with self.subTest(conda_root=str(conda_root)):
                if conda_root == self.conda_root:
                    (conda_root / 'bin/activate').unlink()
                result = self.run_helper('--conda-root', str(conda_root),
                                         '--env', 'goarl_old', '--runs', '1', '--submit')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('readable bin/activate', result.stderr)
                self.assertFalse(self.generated.exists())
                self.assertFalse(self.receipt.exists())
                self.assertFalse((self.root / 'run_workdirs').exists())
                self.assertFalse(self.canonical.exists())
                self.assertEqual(self.recorded_calls(), [])

    def test_identical_generation_reuses_script_and_refuses_modified_script(self):
        options = ('--env', 'goarl_old', '--runs', '1')
        first = self.run_helper(*options)
        self.assertEqual(first.returncode, 0, first.stderr)
        content = self.generated.read_bytes()
        os.utime(str(self.generated), (1_000_000_000, 1_000_000_000))
        timestamp = self.generated.stat().st_mtime_ns
        repeated = self.run_helper(*options)
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(self.generated.read_bytes(), content)
        self.assertEqual(self.generated.stat().st_mtime_ns, timestamp)
        changed = content + b'\n# user-owned change\n'
        self.generated.write_bytes(changed)
        refused = self.run_helper(*options)
        self.assertNotEqual(refused.returncode, 0)
        self.assertEqual(self.generated.read_bytes(), changed)
        self.assertEqual(self.recorded_calls(), [])

    def test_requires_runtime_environment_and_valid_run_count(self):
        for options in ((), ('--runs', '1'), ('--env', 'goarl_old', '--runs', '0'),
                        ('--env', 'goarl_old', '--runs', '11'),
                        ('--env', 'goarl_old', '--runs', 'invalid'),
                        ('--env', '', '--runs', '1'),
                        ('--env', 'bad\nname', '--runs', '1')):
            with self.subTest(options=options):
                result = self.run_helper(*options)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.generated.exists())
                self.assertEqual(self.recorded_calls(), [])

    def test_requires_explicit_resources_and_safe_config_names(self):
        invalid = (
            ('slurm', 'partition', None), ('slurm', 'time', None),
            ('slurm', 'cpus_per_task', None), ('slurm', 'cpus_per_task', '0'),
            ('slurm', 'partition', 'cpu;unsafe'), ('slurm', 'time', '00:00:00'),
            ('DEFAULT', 'gpu_ids', '0'), ('DEFAULT', 'gpu_ids', '-1,0'),
            ('DEFAULT', 'experiment_name', '../outside'), ('DEFAULT', 'experiment_name', '.'),
            ('DEFAULT', 'experiment_name', '..'), ('DEFAULT', 'env', '../outside'),
        )
        for section, key, value in invalid:
            with self.subTest(section=section, key=key, value=value):
                original = self.config[section][key]
                if value is None:
                    del self.config[section][key]
                else:
                    self.config[section][key] = value
                self.write_config()
                result = self.run_helper('--env', 'goarl_old', '--runs', '1')
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.generated.exists())
                self.assertEqual(self.recorded_calls(), [])
                self.config[section][key] = original
        self.write_config()

    def test_explicit_sufficient_gpu_and_memory_requests_are_kept(self):
        self.config['DEFAULT']['gpu_ids'] = '0,1'
        self.config['slurm']['gres'] = 'gpu:fixture:2'
        self.config['slurm']['mem'] = '4G'
        self.write_config()
        result = self.run_helper('--env', 'goarl_old', '--runs', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        script = self.generated.read_text()
        self.assertIn('#SBATCH --gres=gpu:fixture:2\n', script)
        self.assertIn('#SBATCH --mem=4G\n', script)
        self.assertEqual(self.recorded_calls(), [])

    def test_gpu_and_memory_requests_must_match_explicit_resources(self):
        self.config['DEFAULT']['gpu_ids'] = '0,1'
        for gres, mem in (('gpu:1', '4G'), ('gpu:2', '0'),
                          ('gpu:0', '4G'), ('gpu:2;echo unsafe', '4G')):
            with self.subTest(gres=gres, mem=mem):
                self.config['slurm']['gres'] = gres
                self.config['slurm']['mem'] = mem
                self.write_config()
                result = self.run_helper('--env', 'goarl_old', '--runs', '1')
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.generated.exists())
                self.assertEqual(self.recorded_calls(), [])

    def test_environment_config_must_exist_inside_snapshot(self):
        self.config['DEFAULT']['env_config'] = '../outside.json'
        self.write_config()
        result = self.run_helper('--env', 'goarl_old', '--runs', '1')
        self.assertNotEqual(result.returncode, 0)
        del self.config['DEFAULT']['env_config']
        self.write_config()
        (self.root / 'configs/envs_config.json').unlink()
        result = self.run_helper('--env', 'goarl_old', '--runs', '1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.generated.exists())
        self.assertEqual(self.recorded_calls(), [])

    def test_environment_config_cannot_resolve_outside_configs(self):
        self.config['DEFAULT']['env_config'] = 'configs/../src/main.py'
        self.write_config()
        result = self.run_helper('--env', 'goarl_old', '--runs', '1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.generated.exists())
        self.assertEqual(self.recorded_calls(), [])

    def test_config_must_belong_to_a_snapshot_with_main(self):
        outside = self.folder / 'outside.ini'
        outside.write_bytes(self.config_path.read_bytes())
        result = self.run_helper('--env', 'goarl_old', '--runs', '1', config_path=outside)
        self.assertNotEqual(result.returncode, 0)
        (self.root / 'src/main.py').unlink()
        result = self.run_helper('--env', 'goarl_old', '--runs', '1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.generated.exists())
        self.assertEqual(self.recorded_calls(), [])

    def assert_runtime_layout(self, runs):
        for run_id in range(1, runs + 1):
            workdir = self.root / 'run_workdirs' / str(run_id)
            self.assertTrue((workdir / 'trained_models').is_dir())
            self.assertTrue((workdir / 'mytask_logs').is_dir())
            self.assertTrue((workdir / 'configs').is_symlink())
            self.assertEqual((workdir / 'configs').resolve(), self.root / 'configs')
            name = 'PongNoFrameskip-v4_log_' + str(run_id)
            canonical = self.canonical / name
            self.assertTrue(canonical.is_symlink())
            self.assertEqual(os.readlink(str(canonical)),
                             str(workdir / 'logs/launcher_fixture' / name))

    def test_mocked_submissions_preserve_raw_ids_and_argument_boundaries(self):
        conda_env = "/fixture/env's prefix with spaces"
        result = self.run_helper('--env', conda_env, '--runs', '3', '--submit')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.receipt.read_text(),
                         '8101;fixturecluster\n8102;fixturecluster\n8103;fixturecluster\n')
        calls = self.recorded_calls()
        self.assertEqual(len(calls), 3)
        for run_id, arguments in enumerate(calls, 1):
            logs = self.root / 'run_workdirs' / str(run_id) / 'mytask_logs'
            self.assertEqual(arguments, [
                '--parsable', '--output=' + str(logs / 'slurm-%j.out'),
                '--error=' + str(logs / 'slurm-%j.err'), str(self.generated),
                conda_env, str(run_id), str(self.conda_root),
            ])
        self.assert_runtime_layout(3)
        repeated = self.run_helper('--env', conda_env, '--runs', '3', '--submit')
        self.assertNotEqual(repeated.returncode, 0)
        self.assertEqual(self.recorded_calls(), calls)
        self.assertEqual(self.receipt.read_text(),
                         '8101;fixturecluster\n8102;fixturecluster\n8103;fixturecluster\n')

    def test_partial_submission_stops_and_retains_prior_ids_and_failure(self):
        self.environment['MOCK_SBATCH_FAIL_ON'] = '2'
        result = self.run_helper('--env', 'goarl_old', '--runs', '3', '--submit')
        self.assertEqual(result.returncode, 42, result.stderr)
        self.assertEqual(len(self.recorded_calls()), 2)
        self.assertEqual(self.receipt.read_text(), '8101;fixturecluster\n')
        self.assertIn('synthetic sbatch failure', result.stderr)
        self.assertIn('run 2', result.stderr)
        self.assert_runtime_layout(3)
        repeated = self.run_helper('--env', 'goarl_old', '--runs', '3', '--submit')
        self.assertNotEqual(repeated.returncode, 0)
        self.assertEqual(len(self.recorded_calls()), 2)
        self.assertEqual(self.receipt.read_text(), '8101;fixturecluster\n')

    def assert_invalid_scheduler_reply(self, reply, expected_receipt):
        self.environment['MOCK_SBATCH_REPLY'] = reply
        result = self.run_helper('--env', 'goarl_old', '--runs', '3', '--submit')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.recorded_calls()), 1)
        self.assertEqual(self.receipt.read_text(), expected_receipt)
        self.assertIn('invalid/empty parsable ID', result.stderr)
        self.assertIn('inspect scheduler', result.stderr)
        self.assert_runtime_layout(3)
        repeated = self.run_helper('--env', 'goarl_old', '--runs', '3', '--submit')
        self.assertNotEqual(repeated.returncode, 0)
        self.assertEqual(len(self.recorded_calls()), 1)
        self.assertEqual(self.receipt.read_text(), expected_receipt)

    def test_empty_scheduler_reply_stops_without_retry(self):
        self.assert_invalid_scheduler_reply('empty', '')

    def test_malformed_scheduler_reply_is_retained_without_retry(self):
        self.assert_invalid_scheduler_reply('malformed', 'not-a-job-id\n')

    def test_runtime_path_collisions_include_dangling_symlinks(self):
        paths = (self.receipt, self.root / 'run_workdirs', self.canonical)
        for collision in paths:
            with self.subTest(path=str(collision)):
                collision.parent.mkdir(parents=True, exist_ok=True)
                collision.symlink_to(self.folder / 'absent-target')
                result = self.run_helper('--env', 'goarl_old', '--runs', '1', '--submit')
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(collision.is_symlink())
                self.assertEqual(self.recorded_calls(), [])
                collision.unlink()

    def test_invalid_submission_root_refuses_before_script_generation(self):
        wrong_root = self.folder / 'not-an-immutable-snapshot'
        shutil.copytree(str(self.root), str(wrong_root))
        result = self.run_helper('--env', 'goarl_old', '--runs', '1', '--submit',
                                 config_path=wrong_root / 'configs' / self.config_path.name)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list((wrong_root / 'slurm_scripts/our').iterdir()), [])
        self.assertEqual(self.recorded_calls(), [])

    def test_existing_workdir_refuses_before_script_generation(self):
        (self.root / 'run_workdirs').mkdir()
        result = self.run_helper('--env', 'goarl_old', '--runs', '1', '--submit')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.generated.exists())
        self.assertEqual(self.recorded_calls(), [])

    def test_generated_script_parent_cannot_escape_snapshot_through_symlink(self):
        output = self.root / 'slurm_scripts/our'
        output.rmdir()
        outside = self.folder / 'outside-output'
        outside.mkdir()
        output.symlink_to(outside, target_is_directory=True)
        result = self.run_helper('--env', 'goarl_old', '--runs', '1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list(outside.iterdir()), [])
        self.assertEqual(self.recorded_calls(), [])

    def test_generated_script_without_slurm_id_refuses_before_training(self):
        (self.root / 'src/main.py').write_text(
            'from pathlib import Path\n'
            'Path("training-started").write_text("unexpected")\n'
        )
        submitted = self.run_helper('--env', 'goarl_old', '--runs', '1', '--submit')
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        environment = dict(self.environment, PATH=os.environ['PATH'])
        environment.pop('SLURM_JOB_ID', None)
        runtime = subprocess.run(['bash', str(self.generated), 'goarl_old', '1',
                                  str(self.conda_root)],
                                 env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True)
        self.assertNotEqual(runtime.returncode, 0)
        self.assertFalse((self.root / 'run_workdirs/1/training-started').exists())
        self.assertEqual(len(self.recorded_calls()), 1)

    def test_generated_script_propagates_training_failure_with_quoted_paths(self):
        conda_env = "/fixture/env's prefix with spaces"
        submitted = self.run_helper('--env', conda_env, '--runs', '1', '--submit')
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        environment = dict(self.environment, PATH=os.environ['PATH'], SLURM_JOB_ID='fixture')
        runtime = subprocess.run(['bash', str(self.generated), conda_env, '1',
                                  str(self.conda_root)],
                                 env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True)
        self.assertEqual(runtime.returncode, 23, runtime.stderr)
        self.assertEqual(self.activation_log.read_text(), conda_env + '\n')
        self.assertEqual(len(self.recorded_calls()), 1)
        self.assertTrue((self.root / 'run_workdirs/1/mytask_logs/mytask.log.fixture').exists())

    def test_generated_script_requires_a_readable_conda_installation(self):
        submitted = self.run_helper('--env', 'goarl_old', '--runs', '1', '--submit')
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        environment = dict(self.environment, PATH=os.environ['PATH'], SLURM_JOB_ID='fixture')
        invalid_arguments = (
            ('goarl_old', '1'),
            ('goarl_old', '1', 'relative/conda'),
            ('goarl_old', '1', str(self.folder / 'missing Conda')),
        )
        for arguments in invalid_arguments:
            with self.subTest(arguments=arguments):
                runtime = subprocess.run(['bash', str(self.generated), *arguments],
                                         env=environment, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, universal_newlines=True)
                self.assertNotEqual(runtime.returncode, 0)
                self.assertFalse(self.activation_log.exists())
                runtime_log = self.root / 'run_workdirs/1/mytask_logs/mytask.log.fixture'
                self.assertFalse(runtime_log.exists())

    def test_generated_script_rejects_changed_inputs_before_training(self):
        submitted = self.run_helper('--env', 'goarl_old', '--runs', '1', '--submit')
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        for changed in (self.config_path, self.root / 'src/main.py',
                        self.root / 'configs/envs_config.json'):
            with self.subTest(path=str(changed)):
                original = changed.read_bytes()
                changed.write_bytes(original + b'\n')
                environment = dict(self.environment, PATH=os.environ['PATH'], SLURM_JOB_ID='changed')
                runtime = subprocess.run(['bash', str(self.generated), 'goarl_old', '1',
                                          str(self.conda_root)],
                                         env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         universal_newlines=True)
                self.assertNotEqual(runtime.returncode, 0)
                self.assertIn('Snapshot source/config changed', runtime.stderr)
                self.assertEqual(len(self.recorded_calls()), 1)
                changed.write_bytes(original)


if __name__ == '__main__':
    unittest.main()
