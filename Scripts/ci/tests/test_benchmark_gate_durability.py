"""Bounded content-validation fixtures for the Python benchmark drivers; no Swift build."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
DRIVERS = (HERE.parent / 'check_benchmark_build_modes.py', HERE / 'test_benchmark_contracts.py')
REPORTING = HERE / 'test_benchmark_reporting.py'


def load(path):
    spec = importlib.util.spec_from_file_location('gate_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BeyondFixture(Exception):
    """End a synthetic cell before dispatcher compilation, after the report validation under test."""


def probe_modes(case, root):
    modes = load(DRIVERS[0])
    if case == 'command':
        return modes.assert_isolated(['clang', '-o', str(root / 'real' / 'dispatch.o')], [root / 'real'], 'fixture')
    if case == 'compiler-log':
        # Duplicate actual commands are invalid, even if they name the right source.
        source = root / 'dispatch.c'
        return modes.clang_command(f'clang -c {source} -o a.o\nclang -c {source} -o b.o', source)
    if case == 'empty-artifacts':
        return modes.artifacts(root, root / 'retained')
    if case == 'record-overwrite':
        (root / 'fixture.json').write_text('original')
        return modes.run([sys.executable, '-c', 'pass'], root, 'fixture')

    executable = root / 'debug' / 'vectorcore-bench'
    executable.parent.mkdir()
    executable.write_text('synthetic product')

    def run(argv, directory, name, **kwargs):
        if name == 'build':
            return ''
        if name != 'benchmark-absent':
            raise BeyondFixture()
        report = {'metadata': {'coreConfiguration': 'debug', 'benchmarkConfiguration': 'debug',
                               'flags': {'useCKernels': False}, 'selectedCaseIDs': ['dist.euclidean.512.optimized']},
                  'results': [{'iterations': 2}], 'failures': []}
        if case == 'report':
            report['metadata']['flags']['useCKernels'] = True
        Path(argv[-1]).write_text(json.dumps(report))
        return '' if case == 'banner' else 'configuration: debug\n[WARN debug build'

    # Discovery and launch are synthetic; cell's log/report checks execute unchanged.
    with patch.object(modes, 'run', run), patch.object(modes, 'find_executable', return_value=executable), \
         patch.object(modes.products, 'find_executable', return_value=executable), \
         patch.object(modes.products, 'detect_layout', return_value='native'), \
         patch.object(modes, 'artifacts', return_value=[{'fixture': True}]):
        modes.cell('debug', False, root / 'scratch', root, 1)


def probe_contracts(case, root):
    contracts = load(DRIVERS[1])
    if case.startswith('repaired-'):
        rows = []
        for dim, copy_samples in [(512, 524288), (768, 786432), (1536, 1572864)]:
            names = [(f'dot.{dim}.{variant}', 1) for variant in ['generic', 'optimized']]
            names += [(f'normalize.{outcome}.{dim}.{variant}', dim if outcome == 'success' else 1)
                      for outcome in ['success', 'zeroFail'] for variant in ['generic', 'optimized']]
            names += [(f'mem.copy.{dim}', copy_samples)]
            for name, samples in names:
                rows.append({'name': name, 'correctness': {'status': 'valid', 'samples': samples, 'maxAbsError': 0},
                             'boundary': {'inclusions': {'correctnessValidation': 'excluded'}},
                             'sampleNsPerInvocation': [1, 2], 'sampleIterations': [1, 1]})
        report = {'results': rows, 'failures': []}
        if case == 'repaired-missing': rows.pop()
        elif case == 'repaired-duplicate': rows[1] = rows[0]
        elif case == 'repaired-status': rows[0]['correctness']['status'] = 'invalid'
        elif case == 'repaired-samples': rows[0]['correctness']['samples'] = 0
        elif case == 'repaired-boundary': rows[0]['boundary']['inclusions']['correctnessValidation'] = 'included'
        elif case == 'repaired-raw': rows[0]['sampleIterations'] = []
        elif case == 'repaired-copy': rows[-1]['correctness']['maxAbsError'] = 1
        elif case == 'repaired-failure': report['failures'].append({'name': rows[0]['name'], 'reason': 'control'})
        def family_run(argv, directory, name, **kwargs):
            Path(argv[-1]).write_text(json.dumps(report))
            return ''
        return contracts.repaired_observation_contracts(SimpleNamespace(run=family_run), root, str(root / 'binary'))

    def run(argv, directory, name, **kwargs):
        if name == 'compile':
            return ''
        if name.startswith('compare-'):
            (directory / (name + '.stderr')).write_text('')
            return ''  # Required comparator log fragments are deliberately absent.
        if Path(str(argv[0])).name.startswith('python'):
            if case == 'reporting-log':
                return ''  # Required reporting completion evidence is deliberately absent.
            output = Path(argv[-1]); output.mkdir()
            (output / 'result.json').write_text(json.dumps({'marker': 'V02_REPORTING_COMPLETE', 'cases': [{}, {}]}))
            return 'V02_REPORTING_COMPLETE 2'
        stderr = 'finite invalid threshold' if case != 'command' else 'unrelated diagnostic'
        if '--format' in argv:
            if '--strict-correctness' in argv:
                report = {'metadata': {'benchmarkConfiguration': 'release'}, 'failures': [],
                          'results': [{'correctness': {'status': 'invalid' if case == 'report' else 'valid', 'samples': 3}}]}
                Path(argv[-1]).write_text(json.dumps(report))
                stdout = '' if case == 'banner' else 'configuration: release'
                (directory / (name + '.stderr')).write_text('')
                return stdout
            stderr = 'Failed to write'
        if '--ab-only' in argv:
            stderr = '--ab-only incompatible suite'
        (directory / (name + '.stderr')).write_text(stderr)
        return ''

    helper = SimpleNamespace(run=run, write_json=lambda path, value: path.write_text(json.dumps(value)))
    if case == 'comparator-log':
        return contracts.comparator_contracts(helper, root)
    # main imports the real capture helper dynamically; replace only that launch boundary.
    spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module: None))
    with patch.object(contracts.importlib.util, 'spec_from_file_location', return_value=spec), \
         patch.object(contracts.importlib.util, 'module_from_spec', return_value=helper), \
         patch.object(contracts, 'comparator_contracts', return_value=0), \
         patch.object(contracts, 'repaired_observation_contracts', return_value=21), \
         patch.object(sys, 'argv', ['contracts', str(root / 'binary'), '--output', str(root)]):
        contracts.main()


def probe_reporting(case, root):
    reporting = load(REPORTING)

    def run(argv, directory, name, **kwargs):
        if name == 'compile':
            Path(argv[-1]).write_text('synthetic comparator')
        # The first regression comparison must print its hand-derived delta.
        return ''

    with patch.object(reporting.helper, 'run', run), \
         patch.object(sys, 'argv', ['reporting', '--output', str(root / 'reporting')]):
        reporting.main()


class BenchmarkGateDurability(unittest.TestCase):
    def test_selection_driver_rejects_an_empty_selected_case_set_in_every_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / 'benchmark'
            binary.write_text(f'#!{sys.executable}\n'
                              'import json, sys\nfrom pathlib import Path\n'
                              'output = Path(sys.argv[sys.argv.index("--out") + 1])\n'
                              'output.write_text(json.dumps({"results": [], "metadata": {}, "failures": []}))\n')
            binary.chmod(0o755)
            for mode in ([], ['-O'], ['-OO']):
                with self.subTest(mode=mode):
                    output = root / ('normal' if not mode else mode[0])
                    result = subprocess.run([sys.executable, '-B', *mode, str(HERE / 'test_benchmark_selection.py'),
                                             str(binary), '--output', str(output)], capture_output=True, text=True, timeout=15)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn('dot-optimized-512', result.stderr)
                    self.assertFalse((output / 'dot-exclude-512').exists())
                    self.assertNotIn('V02_SELECTION_COMPLETE', result.stdout)

    def test_d02_macro_command_rejects_partial_output_under_optimization(self):
        program = ('import runpy, sys\nfrom pathlib import Path\n'
                   'd02 = runpy.run_path(sys.argv[1])\n'
                   'print(d02["macros"](d02["Runner"](Path(sys.argv[2])), "neon"))\n')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xcrun = root / 'xcrun'
            xcrun.write_text('#!/bin/sh\necho "#define __ARM_NEON 1"\nexit 23\n')
            xcrun.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'])
            for mode in ([], ['-O'], ['-OO']):
                with self.subTest(mode=mode):
                    output = root / ('normal' if not mode else mode[0])
                    (output / 'logs').mkdir(parents=True)
                    result = subprocess.run([sys.executable, '-B', *mode, '-c', program,
                                             str(HERE / 'D02CContract.py'), str(output)],
                                            env=env, capture_output=True, text=True, timeout=15)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn('macros-neon', result.stderr)
                    self.assertIn('#define __ARM_NEON 1', (output / 'logs/macros-neon.log').read_text())

    def run_probe(self, driver, case, optimization):
        return subprocess.run([sys.executable, '-B', *optimization, str(Path(__file__).resolve()),
                               '--probe', driver, case], capture_output=True, text=True, timeout=15)

    def test_negative_command_log_and_report_fixtures_in_all_python_modes(self):
        cases = {'modes': ['command', 'compiler-log', 'empty-artifacts', 'record-overwrite', 'banner', 'report'],
                 'contracts': ['command', 'banner', 'report', 'comparator-log', 'reporting-log', 'repaired-missing', 'repaired-duplicate',
                               'repaired-status', 'repaired-samples', 'repaired-boundary', 'repaired-raw', 'repaired-copy', 'repaired-failure'],
                 'reporting': ['comparison-log']}
        for optimization in [[], ['-O'], ['-OO']]:
            for driver, fixtures in cases.items():
                for case in fixtures:
                    with self.subTest(optimization=optimization, driver=driver, case=case):
                        result = self.run_probe(driver, case, optimization)
                        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertIn('AssertionError', result.stderr, result.stderr)

    def test_valid_content_reaches_the_next_stage_in_all_python_modes(self):
        for optimization in [[], ['-O'], ['-OO']]:
            for driver in ['modes', 'contracts']:
                with self.subTest(optimization=optimization, driver=driver):
                    result = self.run_probe(driver, 'valid', optimization)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = self.run_probe('contracts', 'repaired-valid', optimization)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_python_scripts_reject_optimizable_assert_statements(self):
        scripts = HERE.parents[1]
        for path in sorted(scripts.rglob('*.py')):
            tree = ast.parse(path.read_text())
            if 'tests' in path.relative_to(scripts).parts:
                # Directly invoked benchmark CLIs also have test_ names, but declare no unittest cases.
                suite = any(isinstance(node, ast.ClassDef) and any(
                    ast.unparse(base) in {'unittest.TestCase', 'TestCase'} for base in node.bases) for node in tree.body)
                fixture = path.name.endswith('_fixture.py') and all(
                    isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)) or
                    isinstance(node, (ast.Assign, ast.Expr)) and isinstance(node.value, ast.Constant) for node in tree.body)
                if (path.name.startswith('test_') and suite) or fixture:
                    continue
            with self.subTest(driver=path.name):
                assertions = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
                self.assertEqual(assertions, [], f'{path}: optimization removes assert gates at {assertions}')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--probe':
        with tempfile.TemporaryDirectory() as directory:
            try:
                {'modes': probe_modes, 'contracts': probe_contracts, 'reporting': probe_reporting}[sys.argv[2]](sys.argv[3], Path(directory))
            except BeyondFixture:
                pass
    else:
        unittest.main()
