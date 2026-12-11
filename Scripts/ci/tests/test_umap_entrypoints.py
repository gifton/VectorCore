"""Exercise both CLI entry points, including their summaries, with stand-in processes."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from umap_observation_fixture import control_rows, pca_rows

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
import check_umap_reference as exact
import observe_umap_reference as observer
import umap_reference as ref


class EntrypointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / 'out'
        self.profile = dict(schema=1, id='test-profile', host={'model': 'Mac'}, provider='provider',
                            alphaRevision='a' * 40, acceptedRevision='b' * 40, words={'gold': [1, 2, 3]},
                            cases={'knn-legacy': {'reference': 'gold', 'tolerance': 1e-5}},
                            rowOffsets=[0, 1, 2], neighborIndices=[1, 0])
        self.profile_path = self.root / 'profile.json'
        self.profile_path.write_text(json.dumps(self.profile))
        self.source = {'revision': 'c' * 40, 'dirty': False, 'fixtureSHA256': 'f' * 64}
        self.host = self.enter_patch(ref, 'host_identity', return_value=self.profile['host'])
        self.identity = self.enter_patch(ref, 'source_identity', return_value=self.source)
        self.command = self.enter_patch(ref, 'command_text', side_effect=self.command_text)
        self.process = self.enter_patch(ref, 'bounded_run', side_effect=self.exact_process)
        self.stdout = StringIO()
        self.executables = {}

    def enter_patch(self, obj, name, **behavior):
        patcher = patch.object(obj, name, **behavior)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def command_text(self, argv):
        if argv == ['xcrun', '--find', 'swift']:
            return '/test/swift'
        if argv[:2] == ['git', 'rev-parse']:
            return argv[2].split('^')[0]
        self.assertEqual(argv[-1], '--show-bin-path')
        return str(self.binary_directory(argv))

    def binary_directory(self, argv):
        return Path(argv[argv.index('--package-path') + 1]) / '.build' / argv[argv.index('-c') + 1]

    def exact_process(self, argv, log, *, env, **limits):
        data = json.loads(env['VECTORCORE_UMAP_REFERENCE_CONTEXT'])
        self.assertEqual(env['VECTORCORE_UMAP_CHECK_BASELINE_BITS'], '1')
        self.assertGreater(limits['timeout'], 900)
        self.assertEqual(argv, ['/test/swift', 'test', '-c', data['configuration'], '--filter', ref.FILTER])
        context = {key: data[key] for key in ('runID', 'profile', 'fixtureSHA256', 'configuration')}
        for name, words in data['oracle'].items():
            receipt = dict(context, mode='exact', provider=self.profile['provider'], caseID=name,
                           wordCount=len(words), words=words)
            (Path(data['directory']) / (name + '.json')).write_text(json.dumps(receipt))
        return 0

    def run_exact(self):
        with patch.object(sys, 'argv', ['exact', '--output', str(self.out), '--profile', str(self.profile_path)]), redirect_stdout(self.stdout):
            exact.main()

    def summary(self):
        return json.loads((self.out / 'summary.json').read_text())

    def test_exact_runs_both_configurations_and_validates_receipts(self):
        self.run_exact()
        summary = self.summary()
        self.assertEqual(summary['status'], 'passed')
        self.assertEqual({k: (v['cases'], v['words']) for k, v in summary['configurations'].items()},
                         {'debug': (1, 3), 'release': (1, 3)})
        self.assertEqual(self.process.call_count, 2)

    def test_wrong_host_points_to_update_procedure(self):
        self.host.return_value = {'model': 'other'}
        self.expect_exact_failure('Docs/UMAP_Reference_Checks.md#os-xcode-or-machine-updates')
        self.process.assert_not_called()

    def expect_exact_failure(self, message):
        with self.assertRaises(SystemExit):
            self.run_exact()
        summary = self.summary()
        self.assertEqual(summary['status'], 'failed')
        self.assertIn(message, summary['error'])

    def test_dirty_tree_stops_before_build(self):
        self.source['dirty'] = True
        self.expect_exact_failure('commit the candidate')
        self.process.assert_not_called()

    def test_failing_child_is_recorded(self):
        self.process.side_effect = None
        self.process.return_value = 9
        self.expect_exact_failure('process failed: 9')
        self.assertEqual(self.summary()['configurations']['debug']['exitCode'], 9)

    def test_missing_receipt_after_successful_child(self):
        self.process.side_effect = None
        self.process.return_value = 0
        self.expect_exact_failure('incomplete comparison inventory')

    def test_source_changes_during_exact_run(self):
        self.identity.side_effect = [self.source, dict(self.source, dirty=True)]
        self.expect_exact_failure('changed during reference execution')

    def test_timeout_writes_the_process_error(self):
        self.process.side_effect = subprocess.TimeoutExpired('swift test', 1200)
        self.expect_exact_failure('timed out')

    def fake_git(self, argv, **kwargs):
        if argv[:2] == ['git', 'archive']:
            with zipfile.ZipFile(argv[argv.index('--output') + 1], 'w') as archive:
                archive.writestr('revision', argv[-1])
        else:
            self.assertEqual(argv[:2], ['git', 'cat-file'])
        return subprocess.CompletedProcess(argv, 0)

    def observation_process(self, argv, log, *, env, timeout=None):
        if argv[:2] == ['swift', 'build']:
            client = Path(argv[argv.index('--package-path') + 1])
            manifest = (client / 'Package.swift').read_text()
            value = manifest.split('.package(name: "VectorCore", path: ', 1)[1]
            dependency = Path(json.JSONDecoder().raw_decode(value)[0])
            revision = self.source['revision'] if dependency == ref.ROOT else (dependency / 'revision').read_text()
            self.executables[self.binary_directory(argv) / 'Capture'] = revision
            return 0
        self.assertEqual(timeout, 60)
        revision = self.executables[Path(argv[0])]
        label = {self.profile['alphaRevision']: 'alpha', self.profile['acceptedRevision']: 'accepted',
                 self.source['revision']: 'candidate'}[revision]
        attempt = log.stem.rsplit('-', 1)[1]
        capture = dict(cases={'knn-legacy': [1, 2, 3]}, provider='provider', rowOffsets=[0, 1, 2],
                       neighborIndices=[1, 0], controlOnly=control_rows(), pca=pca_rows(), builtRevision=revision)
        lines = self.capture_lines(label, int(attempt), capture)
        log.write_text(''.join('UMAP_CAPTURE_JSON ' + json.dumps(record) + '\n' for record in lines))
        return 0

    def capture_lines(self, label, attempt, capture):
        return [capture]

    def run_observer(self):
        self.process.side_effect = self.observation_process
        with patch.object(ref, 'load_profile', return_value=self.profile), patch.object(observer.subprocess, 'run', side_effect=self.fake_git), \
                patch.object(sys, 'argv', ['observe', '--configuration', 'debug', '--output', str(self.out)]), redirect_stdout(self.stdout):
            observer.main()

    def expect_observer_failure(self, message):
        with self.assertRaises(SystemExit) as failure:
            self.run_observer()
        # Python prints a string passed to sys.exit and exits with status 1.
        code = failure.exception.code
        self.assertEqual(1 if isinstance(code, str) else code, 1)
        summary = self.summary()
        self.assertFalse(summary['passed'])
        self.assertIn(message, summary.get('error', 'comparison failed'))

    def test_observer_counts_compared_cases_and_writes_table(self):
        self.run_observer()
        self.assertEqual(self.stdout.getvalue().splitlines()[-1],
                         '1 frozen case passed the historical budgets and exact controls. '
                         '10 control-only cases matched the alpha for both revisions. Each capture ran twice.')
        self.assertTrue(self.summary()['passed'])
        self.assertEqual(self.process.call_count, 9)
        for label, revision in [('candidate', self.source['revision']), ('accepted', self.profile['acceptedRevision']),
                                ('alpha', self.profile['alphaRevision'])]:
            self.assertEqual(json.loads((self.out / (label + '.json')).read_text())['builtRevision'], revision)
        table = (self.out / 'deviations.md').read_text()
        for name in ('knn-legacy', 'pca-sketch', 'pruned-multiblock'):
            self.assertIn(name, table)

    def test_revision_mismatch_stops_before_build(self):
        self.command.side_effect = None
        self.command.return_value = 'wrong revision'
        self.expect_observer_failure('pinned reference revision mismatch')
        self.process.assert_not_called()

    def test_missing_capture_marker(self):
        self.capture_lines = lambda label, attempt, capture: []
        self.expect_observer_failure('marker missing or duplicated')

    def test_doubled_capture_marker(self):
        self.capture_lines = lambda label, attempt, capture: [capture, capture]
        self.expect_observer_failure('marker missing or duplicated')

    def test_fresh_processes_disagree(self):
        self.capture_lines = lambda label, attempt, capture: [dict(capture, cases={'knn-legacy': [attempt]})]
        self.expect_observer_failure('not repeatable')

    def test_provider_mismatch(self):
        self.capture_lines = lambda label, attempt, capture: [dict(capture, provider=label)]
        self.expect_observer_failure('provider mismatch')

    def test_observer_rejects_accepted_control_only_drift(self):
        self.check_large_drift('accepted')

    def test_observer_rejects_candidate_control_only_drift(self):
        self.check_large_drift('candidate')

    def check_large_drift(self, revision):
        def drift(label, attempt, capture):
            if label == revision:
                capture['controlOnly']['pca-sketch']['coordinates'][1] += 1
            return [capture]
        self.capture_lines = drift
        self.expect_observer_failure('comparison failed')
        summary = self.summary()
        self.assertTrue(summary['comparison']['passed'])
        pair = summary['controlOnly']['cases']['pca-sketch']
        self.assertEqual({label for label, row in pair.items() if not row['passed']}, {revision})
        self.assertEqual(pair[revision]['coordinates']['maxULP'], 1)
        rows = [line.strip('|').split('|') for line in (self.out / 'deviations.md').read_text().splitlines()
                if line.startswith(('| pca-sketch |', '| pruned-multiblock |'))]
        self.assertCountEqual([(row[0].strip(), row[1].strip(), row[-1].strip()) for row in rows],
                              [(case, label, 'FAIL' if (case, label) == ('pca-sketch', revision) else 'pass')
                               for case in ('pca-sketch', 'pruned-multiblock') for label in ('accepted', 'candidate')])

    def test_only_direct_pca_drift_fails_the_observer(self):
        for changed in ({'accepted'}, {'candidate'}, {'candidate', 'accepted'}):
            with self.subTest(changed=changed):
                self.out = self.root / ('drift-' + '-'.join(sorted(changed)))
                def drift(label, attempt, capture):
                    if label in changed:
                        capture['pca']['noPower']['fit.mean'][0] = 1 << 63
                    return [capture]
                self.capture_lines = drift
                self.expect_observer_failure('comparison failed')
                summary = self.summary()
                self.assertTrue(summary['comparison']['passed'] and summary['controlOnly']['passed'])
                failed = {(case, label) for case, pair in summary['pca']['cases'].items()
                          for label, row in pair.items() if not row['passed']}
                self.assertEqual(failed, {('noPower', label) for label in changed})
                table = (self.out / 'deviations.md').read_text()
                for label in ('candidate', 'accepted'):
                    row = summary['pca']['cases']['noPower'][label]['fields']['fit.mean']
                    self.assertEqual(row['different'], int(label in changed))
                    self.assertIn(f"| noPower | {label} | {int(label in changed)} |", table)

    def test_accepted_second_capture_rejects_boolean_in_integer_words(self):
        def wrong_type(label, attempt, capture):
            if label == 'accepted' and attempt == 1:
                capture['pca']['exactSmall']['batch'][0] = False
            return [capture]
        self.capture_lines = wrong_type
        self.expect_observer_failure('accepted is not repeatable')
        self.assertFalse((self.out / 'accepted.json').exists())

    def test_observer_rejects_one_ulp_in_only_a_frozen_case(self):
        def drift(label, attempt, capture):
            if label == 'candidate':
                capture['cases']['knn-legacy'][1] += 1
            return [capture]
        self.capture_lines = drift
        self.expect_observer_failure('comparison failed')
        summary = self.summary()
        self.assertTrue(summary['controlOnly']['passed'])
        self.assertFalse(summary['comparison']['passed'])
        self.assertEqual(summary['comparison']['cases']['knn-legacy']['sameRunner']['maxULP'], 1)
