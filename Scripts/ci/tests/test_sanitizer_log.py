"""Selected sanitizer executions, dyld loads and Q03 captures."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_sanitizers as driver
from check_sanitizers import verify_body

TAIL = '\nTest run with 1 test in 1 suite passed after 0.1 seconds.\n'


def transcript(suite='S', body='testF()', output=''):
    return (f'◇ Test run started.\n↳ Testing Library Version: 123\n◇ Suite {suite} started.\n'
            f'◇ Test {body} started.\n{output}✔ Test {body} passed after 0.01 seconds.\n'
            f'✔ Suite {suite} passed after 0.1 seconds.' + TAIL)


def loads(pid, *images):
    return ''.join(f'dyld[{pid}]: <abcdef12-1234-5678-9abc-{n:012x}> {image}\n'
                   for n, image in enumerate(images))


def command_record(directory, name, pid, out, err):
    record = {'pid': pid, 'status': 'completed', 'exit': 0, 'timeout': False}
    for stream, text in [('stdout', out), ('stderr', err)]:
        file = directory / (name + '.' + stream)
        file.write_text(text)
        record[stream] = {'path': str(file), 'sha256': driver.sha(file), 'bytes': file.stat().st_size}
    driver.write_json(directory / (name + '.json'), record)
    return record, out + err


class VerifyBodyTests(unittest.TestCase):
    function = {'id': 'S/testF', 'displayName': 'testF()'}
    custom = {'id': 'S/testF', 'displayName': 'custom name'}

    def test_conflicting_evidence_does_not_hide_behind_a_pass(self):
        good = ('◇ Test run started.\n◇ Suite S started.\n◇ Test testF() started.\n'
                '✔ Test testF() passed after 0.1 seconds.\n✔ Suite S passed after 0.1 seconds.' + TAIL)
        verify_body(self.function, good)
        for extra in ['✘ Test run with 2 tests in 1 suite failed after 1 second.',
                      '✔ Test testF() passed after 0.1 seconds.', '◇ Test another() started.',
                      'Test testF() was cancelled after 0.1 seconds.', 'Suite S failed.',
                      'WARNING: ThreadSanitizer: data race', '==42==ERROR: AddressSanitizer: heap-buffer-overflow',
                      'Compile Other.swift']:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                verify_body(self.function, good + extra + '\n')
        with self.assertRaises(ValueError):
            verify_body(self.function, good.replace('Suite S ', 'Suite Other '))

    def test_incomplete_duplicate_misordered_and_unrelated_events(self):
        good = transcript()
        events = good.splitlines(keepends=True)
        for line in events:
            if 'Testing Library' not in line:
                for replacement in ['', line + line]:
                    with self.subTest(line=line, replacement=replacement), self.assertRaises(ValueError):
                        verify_body(self.function, good.replace(line, replacement))
        for log in [good.replace(events[3], '').replace(events[4], events[4] + events[3]),
                    good.replace('1 suite', '2 suites'), good.replace('testF()', 'other()'),
                    good.replace('testF() passed', 'testF() passed with 1 issue'),
                    good.replace('✔ Test', '✘ Test'), 'echo ' + good,
                    good + "Test Case '-[M.S testOther]' passed (0.1 seconds).\n",
                    good + 'Executed 1 test, with 0 failures\n', good + '✘ Suite Other failed.\n']:
            with self.subTest(log=log), self.assertRaises(ValueError):
                verify_body(self.function, log)

    def test_function_name_rendering(self):
        verify_body(self.function, transcript())
        verify_body(self.function, transcript().replace('◇ ', '').replace('✔ ', ''))
        verify_body(self.function, transcript().replace('◇', '\U001007c8').replace('✔', '\U0010105b'))
        verify_body(self.function, transcript().replace('✔', '\x1b[32m✔\x1b[0m'))
        verify_body(self.function, transcript().replace('✔', '  ✔\ufe0e'))

    def test_custom_name_old_and_aka_renderings(self):
        for alias in ['', " (aka 'testF()')"]:
            verify_body(self.custom, transcript(body='"custom name"' + alias))
        rows = driver.sanitizer_manifest(driver.ROOT)['sanitizers']['address']
        row = next(r for r in rows if r['id'].startswith('MemoryPoolTests/'))
        for alias in ['', " (aka 'MemoryPoolTests')"]:
            verify_body(row, transcript('"Memory Pool Tests"' + alias, row['displayName']))
        for suite in ['"Memory Pool Tests" (aka \'Other\')', '"Other"', 'Other']:
            with self.subTest(suite=suite), self.assertRaises(ValueError):
                verify_body(row, transcript(suite, row['displayName']))

    def test_wrong_aka_missing_pass_and_skips_are_rejected(self):
        good = transcript(body='"custom name"')
        for log in [transcript(body='"custom name" (aka \'other()\')'),
                    good.replace(' passed ', ' skipped '), good + 'Test "custom name" skipped.\n',
                    good + 'Test "custom name" recorded an issue at File.swift:12\n']:
            with self.subTest(log=log), self.assertRaises(ValueError):
                verify_body(self.custom, log)

    def test_swift_6_0_run_summary(self):
        # Xcode 16.2 omits "in N suites".
        body = transcript().removesuffix(TAIL) + '\n'
        verify_body(self.function, body + '✔ Test run with 1 test passed after 7.797 seconds.\n')
        for tail in ['✔ Test run with 0 tests passed after 0.006 seconds.\n',
                     '✔ Test run with 2 tests passed after 0.1 seconds.\n',
                     '✘ Test run with 1 test failed after 0.013 seconds with 1 issue.\n']:
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                verify_body(self.function, body + tail)

    def test_cancelled_body_is_rejected_even_when_started(self):
        for row, name in [(self.custom, '"custom name" (aka \'testF()\')'), (self.function, 'testF()')]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                verify_body(row, transcript(body=name).replace(name + ' passed', name + ' was cancelled'))

    def test_diagnostics_and_rebuilds_in_either_stream(self):
        good = transcript(output='[diagnostics] FP16 batch: 8 events, 1 rounded overflows, 1 rounded underflows\n')
        verify_body(self.function, 'debug: skipped optional logging, no AddressSanitizer findings', good)
        verify_body(self.function, good, 'dyld[22]: move delayed to loaded: SomeLibrary')
        verify_body(self.function, good, 'running under ThreadSanitizer')
        for message in ['SUMMARY: AddressSanitizer: stack-buffer-overflow', 'AddressSanitizer:DEADLYSIGNAL',
                        'ThreadSanitizer: reported 1 warnings', 'FATAL: ThreadSanitizer: unexpected memory mapping',
                        'ERROR: LeakSanitizer: detected memory leaks', 'Compile', 'Compile File.swift',
                        'Link Tests (arm64)', '[1/2] Linking Tests', '[3/4] Emitting module Foo',
                        'Emitting module for Foo', 'Compiling Foo', 'SwiftCompile normal arm64',
                        'Building for debugging...', 'Build complete! (0.1s)', 'Test other() skipped.',
                        'WARNING: ThreadSanitizer', '✘ Test run with 1 test failed after 1 second.',
                        '✘ Issue recorded at File.swift:12']:
            for streams in [(good, message), (message, good)]:
                with self.subTest(message=message, first=streams[0] == good), self.assertRaises(ValueError):
                    verify_body(self.function, *streams)


def child_capture(directory, host, bundle, runtime, env):
    capture = directory / 'Q03-child-concurrency-example.log'
    progress = ('Q03_BODY_BEGIN concurrency\n[diagnostics] Mixed precision diagnostics enabled\n'
                'Q03_WORKERS_JOINED completedLoops=[2000, 2000, 2000, 2000, 2000, 2000]\n'
                'Q03_STABLE_TOTALS_JOINED\nQ03_ATOMIC_BATCHES_JOINED\n'
                'Q03_RESULT concurrency\nQ03_BODY_END concurrency\n')
    capture.write_text(loads(81, host, runtime, bundle) + transcript('FP16DiagnosticsBoundaryTests', 'childProbe()', progress))
    environment = {key: value for key, value in env.items() if key.startswith(('Q03_', 'DYLD_', 'TSAN_'))}
    environment['Q03_SCENARIO'] = 'concurrency'
    data = dict(pid=81, scenario='concurrency', cleaned=True, timeout=False, exit=0, terminationReason=1,
                executionDeadlineSeconds=45, cleanupDeadlineSeconds=2, environment=environment,
                host=str(host), hostSHA256=driver.sha(host), loadedBundle=str(bundle), loadedBundleSHA256=driver.sha(bundle),
                arguments=['--test-bundle-path', str(bundle), str(bundle), '--testing-library', 'swift-testing',
                           '--filter', 'FP16DiagnosticsBoundaryTests/childProbe'],
                log=str(capture), logSHA256=driver.sha(capture))
    driver.write_json(capture.with_suffix('.json'), data)
    return f'Q03 child scenario=concurrency exit=0 timeout=false capture={capture}\n'


class ExecutionEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'with spaces'
        self.root.mkdir()
        self.host = self.root / 'swiftpm-testing-helper'
        self.bundle = self.root / 'Tests.xctest/Contents/MacOS/Tests'
        self.runtime = self.root / 'libclang_rt.tsan_osx_dynamic.dylib'
        self.images = (self.host, self.bundle, self.runtime)
        for image in self.images:
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_text(image.name)
        self.env = dict(TSAN_OPTIONS='halt_on_error=1', Q03_TSAN='1', Q03_CHILD_LOG_DIR=str(self.root),
                        DYLD_LIBRARY_PATH='/libraries', DYLD_FRAMEWORK_PATH='/frameworks',
                        DYLD_INSERT_LIBRARIES=str(self.runtime), DYLD_PRINT_LIBRARIES='1')
        self.notice = child_capture(self.root, *self.images, self.env)
        self.file, = self.root.glob('Q03-*.json')
        self.capture = self.file.with_suffix('.log')
        self.data = json.loads(self.file.read_text())

    def test_image_paths_pid_load_shape_and_other_runtimes(self):
        alias = self.root / 'toolchain alias'
        alias.symlink_to(self.host)
        good = loads(76, *self.images)
        notices = ('dyld[76]: has interposing tuples so cannot be delayed: libclang_rt.tsan_osx_dynamic.dylib\n'
                   f'dyld[76]: move delayed to loaded: {self.runtime}\n'
                   'dyld[76]: move loaded to delayed: Library\n')
        driver.verify_loads(good + notices + loads(76, '/usr/lib/libsystem_sanitizers.dylib'),
                            76, alias, self.bundle, self.runtime)
        driver.verify_loads(good.replace(']: ', ']:\t').replace('> ', '>  '), 76, *self.images)
        with self.assertRaisesRegex(ValueError, 'Malformed dyld'):
            driver.verify_loads(good + 'dyld[76]: <bad> /extra/libclang_rt.asan_osx_dynamic.dylib', 76, *self.images)
        for image in self.images:
            line, = [line for line in good.splitlines() if line.endswith(str(image))]
            for replacement in [str(image), 'echo ' + line, line + '.old', line.replace('[76]', '[77]'),
                                line.replace('abcdef12', 'invalid'), line + '\n' + line]:
                with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                    driver.verify_loads(good.replace(line, replacement), 76, *self.images)
        for short in ['tsan', 'asan', 'ubsan']:
            with self.subTest(short=short), self.assertRaises(ValueError):
                driver.verify_loads(good + loads(76, f'/other/libclang_rt.{short}_osx_dynamic.dylib'), 76, *self.images)

    def test_record_stream_boundary_and_pid(self):
        err = loads(76, *self.images) + transcript()
        record, _ = command_record(self.root, 'body', 76, 'unterminated debug text', err)
        driver.verify_execution(VerifyBodyTests.function, record, *self.images)
        with self.assertRaises(ValueError):
            driver.verify_execution(VerifyBodyTests.function, dict(record, pid=7), *self.images)
        Path(record['stdout']['path']).write_text('changed')
        with self.assertRaises(ValueError):
            driver.verify_execution(VerifyBodyTests.function, record, *self.images)
        record, _ = command_record(self.root, 'other', 76, self.notice, err)
        with self.assertRaisesRegex(ValueError, 'Unexpected Q03'):
            driver.verify_execution(VerifyBodyTests.function, record, *self.images)

    def verify_child(self, notice=None):
        return driver.verify_q03(self.root, *self.images, self.env, 76, self.notice if notice is None else notice)

    def test_child_metadata_and_environment(self):
        self.verify_child()
        self.file.write_text('{"exit": 1, ' + self.file.read_text()[1:])
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            self.verify_child()
        bad = dict(pid=76, exit=False, terminationReason=True, timeout=0, cleaned=1, scenario='records',
                   executionDeadlineSeconds=46, cleanupDeadlineSeconds=3, log='/elsewhere.log',
                   host=str(self.bundle), loadedBundle=str(self.host), hostSHA256='0'*64, loadedBundleSHA256='0'*64,
                   arguments=self.data['arguments'][:-1] + ['Another/childProbe'])
        for key in self.data:
            fields = dict(self.data)
            del fields[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                driver.write_json(self.file, fields)
                self.verify_child()
        for key, value in bad.items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                driver.write_json(self.file, dict(self.data, **{key: value}))
                self.verify_child()
        env = self.data['environment']
        settings = [(key, 'other') for key in env]
        settings += [('Q03_UNSAFE_BASELINE', '0'), ('Q03_UNSAFE_BASELINE', '1'),
                     ('DYLD_INSERT_LIBRARIES', str(self.runtime) + ':/extra'),
                     ('DYLD_INSERT_LIBRARIES', '/other/' + self.runtime.name)]
        for key, value in settings:
            with self.subTest(setting=key, value=value), self.assertRaises(ValueError):
                driver.write_json(self.file, dict(self.data, environment=dict(env, **{key: value})))
                self.verify_child()

    def test_child_requires_exact_local_capture_and_parent_notice(self):
        for notice in ['', self.notice * 2, self.notice + 'Q03 child scenario=records\n',
                       self.notice.replace('exit=0', 'exit=1'), self.notice.replace('example', 'another')]:
            with self.subTest(notice=notice), self.assertRaises(ValueError):
                self.verify_child(notice)
        other = self.root / 'Q03-child-records-other.json'
        other.write_text('{}')
        with self.assertRaises(ValueError):
            self.verify_child()
        other.unlink()
        real = self.capture.rename(self.root / 'outside.log')
        self.capture.symlink_to(real)
        with self.assertRaises(ValueError):
            self.verify_child()

    def test_child_checks_rehashed_log_and_ordered_progress_inside_body(self):
        good = self.capture.read_text()
        self.capture.write_text(good + 'changed')
        with self.assertRaises(ValueError):
            self.verify_child()
        invalid = ['\n'.join(driver.Q03_MARKERS), good.replace('2000', '1999', 1),
                   good + self.notice,
                   good.replace('childProbe() passed', 'childProbe() failed'), good.replace('childProbe()', 'other()'),
                   good.replace('[81]', '[76]'), good.replace(str(self.runtime), '/other'),
                   good + 'Test run with 0 tests passed after 0.1 seconds.\n',
                   good + 'WARNING: ThreadSanitizer: data race\n', good + 'Q03_WORKER_DEADLINE\n',
                   good + 'Link Tests (arm64)\n', good.replace('Q03_BODY_BEGIN concurrency\n', ''),
                   'Q03_BODY_BEGIN concurrency\n' + good.replace('Q03_BODY_BEGIN concurrency\n', '')]
        for marker in driver.Q03_MARKERS:
            invalid.extend(good.replace(marker, new) for new in ['', ' ' + marker, marker + ' extra', marker + '\n' + marker])
        for left, right in zip(driver.Q03_MARKERS, driver.Q03_MARKERS[1:]):
            invalid.append(good.replace(left, 'TEMP').replace(right, left).replace('TEMP', right))
        for index, changed in enumerate(invalid):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.capture.write_text(changed)
                driver.write_json(self.file, dict(self.data, logSHA256=driver.sha(self.capture)))
                self.verify_child()


class DirectSanitizerHostTests(unittest.TestCase):
    """Direct host launch preserves the manifest selection and loader environment."""

    def test_direct_host_configuration_preserves_body_filters_and_sanitizer_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            toolchain, platform = root / 'toolchain/usr', root / 'MacOSX.platform'
            host = toolchain / 'libexec/swift/pm/swiftpm-testing-helper'
            swift = toolchain / 'bin/swift'
            for file in (host, swift):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            for sanitizer, short in [('address', 'asan'), ('thread', 'tsan')]:
                runtime = toolchain / ('lib/clang/21/lib/darwin/libclang_rt.' + short + '_osx_dynamic.dylib')
                runtime.parent.mkdir(parents=True, exist_ok=True)
                runtime.touch()
                original = {'ASAN_OPTIONS': 'detect_leaks=0:halt_on_error=1',
                            'TSAN_OPTIONS': 'halt_on_error=1', 'Q03_TSAN': '1', 'PATH': '/bin'}
                selected_host, selected_runtime, environment = driver.sanitizer_host_environment(
                    swift, platform, sanitizer, original)
                self.assertEqual(selected_host, host)
                self.assertEqual(selected_runtime, runtime)
                self.assertEqual(environment['DYLD_INSERT_LIBRARIES'], str(runtime))
                self.assertEqual(environment['DYLD_PRINT_LIBRARIES'], '1')
                self.assertIn(str(toolchain / 'lib/swift/macosx/testing'), environment['DYLD_LIBRARY_PATH'].split(':'))
                self.assertIn(str(platform / 'Developer/usr/lib'), environment['DYLD_LIBRARY_PATH'].split(':'))
                self.assertEqual(environment['DYLD_FRAMEWORK_PATH'].split(':'),
                                 [str(platform / 'Developer/Library/Frameworks'),
                                  str(platform / 'Developer/Library/PrivateFrameworks')])
                for key, value in original.items():
                    self.assertEqual(environment[key], value)
                self.assertNotIn('DYLD_INSERT_LIBRARIES', original)
                rows = driver.sanitizer_manifest(driver.ROOT)['sanitizers'][sanitizer]
                for row in rows:
                    bundle = root / 'a bundle.xctest/Contents/MacOS/bundle'
                    command = driver.sanitizer_test_command(host, bundle, row['filter'])
                    self.assertEqual(command, [str(host), '--test-bundle-path', str(bundle), '--filter',
                                               row['filter'], str(bundle), '--testing-library', 'swift-testing'])

    def test_selected_framework_roots_replace_inherited_paths_for_each_sanitizer(self):
        for sanitizer, short in [('address', 'asan'), ('thread', 'tsan')]:
            with self.subTest(sanitizer=sanitizer), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                swift = root / 'toolchain/usr/bin/swift'
                host = root / 'toolchain/usr/libexec/swift/pm/swiftpm-testing-helper'
                runtime = root / ('toolchain/usr/lib/clang/17/lib/darwin/libclang_rt.' + short + '_osx_dynamic.dylib')
                for file in [swift, host, runtime]:
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.touch()
                platform = root / 'selected platform/MacOSX.platform'
                public = platform / 'Developer/Library/Frameworks'
                private = platform / 'Developer/Library/PrivateFrameworks'
                _, _, environment = driver.sanitizer_host_environment(
                    swift, platform, sanitizer, {'DYLD_FRAMEWORK_PATH': '/unrelated/developer/Frameworks'})
                self.assertEqual(environment['DYLD_FRAMEWORK_PATH'].split(':'), [str(public), str(private)])

    def test_alias_paths_select_one_canonical_runtime_for_each_sanitizer(self):
        for sanitizer, short in [('address', 'asan'), ('thread', 'tsan')]:
            for alias_kind in ['version directory', 'runtime file']:
                with self.subTest(sanitizer=sanitizer, alias_kind=alias_kind), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    swift = root / 'usr/bin/swift'
                    swift.parent.mkdir(parents=True)
                    swift.touch()
                    host = root / 'usr/libexec/swift/pm/swiftpm-testing-helper'
                    host.parent.mkdir(parents=True)
                    host.touch()
                    clang = root / 'usr/lib/clang'
                    runtime = clang / ('17/lib/darwin/libclang_rt.' + short + '_osx_dynamic.dylib')
                    runtime.parent.mkdir(parents=True)
                    runtime.write_bytes(b'one runtime image')
                    alias = clang / ('17.0.0/lib/darwin/' + runtime.name)
                    if alias_kind == 'version directory':
                        (clang / '17.0.0').symlink_to('17', target_is_directory=True)
                    else:
                        alias.parent.mkdir(parents=True)
                        alias.symlink_to(runtime)
                    self.assertTrue(alias.samefile(runtime))
                    _, selected, environment = driver.sanitizer_host_environment(swift, root / 'platform', sanitizer, {})
                    self.assertEqual(selected, runtime)
                    self.assertEqual(environment['DYLD_INSERT_LIBRARIES'], str(runtime))

    def test_missing_or_distinct_canonical_runtimes_are_rejected_for_each_sanitizer(self):
        for sanitizer, short in [('address', 'asan'), ('thread', 'tsan')]:
            for contents in [(b'first image', b'second image'), (b'identical bytes', b'identical bytes')]:
                with self.subTest(sanitizer=sanitizer, contents=contents), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    swift = root / 'usr/bin/swift'
                    swift.parent.mkdir(parents=True)
                    swift.touch()
                    host = root / 'usr/libexec/swift/pm/swiftpm-testing-helper'
                    host.parent.mkdir(parents=True)
                    host.touch()
                    with self.assertRaisesRegex(ValueError, 'exactly one.*runtime'):
                        driver.sanitizer_host_environment(swift, root / 'platform', sanitizer, {})
                    for version, content in zip(['17', '17.0.0'], contents):
                        runtime = root / ('usr/lib/clang/' + version + '/lib/darwin/libclang_rt.' + short + '_osx_dynamic.dylib')
                        runtime.parent.mkdir(parents=True)
                        runtime.write_bytes(content)
                    with self.assertRaisesRegex(ValueError, 'exactly one.*runtime'):
                        driver.sanitizer_host_environment(swift, root / 'platform', sanitizer, {})


class SanitizerConfigurationTests(unittest.TestCase):
    def test_isolation_kind_must_match_the_parent_before_launch(self):
        from unittest.mock import patch
        manifest = driver.sanitizer_manifest(driver.ROOT)
        rows = manifest['sanitizers']['thread']
        parent, = [row for row in rows if row['kind'] == 'isolated parent and child']
        parent['kind'] = rows[0]['kind']
        rows[0]['kind'] = 'isolated parent and child'
        with tempfile.TemporaryDirectory() as directory:
            argv = ['check_sanitizers.py', '--sanitizer', 'thread', '--scratch-root', directory,
                    '--output', str(Path(directory) / 'output')]
            with patch.object(sys, 'argv', argv), patch.object(driver, 'sanitizer_manifest', return_value=manifest), \
                    patch.object(driver, 'find_swift') as lookup, self.assertRaisesRegex(ValueError, 'isolated'):
                driver.main()
            lookup.assert_not_called()

    def test_configuration_agrees_across_build_discovery_execution_and_evidence(self):
        from unittest.mock import patch
        cases = [([], 'debug', False), (['--configuration', 'debug'], 'debug', False),
                 (['--configuration', 'release'], 'release', False), ([], 'debug', True)]
        for sanitizer in ['address', 'thread']:
            for selection, configuration, corrupt in cases:
                with self.subTest(sanitizer=sanitizer, selection=selection, corrupt=corrupt), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    output = root / 'output'
                    bin_path = root / configuration
                    short = {'address': 'asan', 'thread': 'tsan'}[sanitizer]
                    host, runtime = root / 'helper', root / f'libclang_rt.{short}_osx_dynamic.dylib'
                    env = dict(TSAN_OPTIONS='halt_on_error=1', DYLD_LIBRARY_PATH='/libraries',
                               DYLD_FRAMEWORK_PATH='/frameworks', DYLD_PRINT_LIBRARIES='1',
                               DYLD_INSERT_LIBRARIES=str(runtime))
                    host.write_bytes(b'host')
                    runtime.write_bytes(b'runtime')
                    rows = driver.sanitizer_manifest(driver.ROOT)['sanitizers'][sanitizer]
                    targets = {driver.target_of_filter(row['filter']) for row in rows}
                    bundles = {target: bin_path / (target + '.xctest') / 'Contents/MacOS' / target for target in targets}
                    for bundle in bundles.values():
                        bundle.parent.mkdir(parents=True, exist_ok=True)
                        bundle.write_bytes(configuration.encode())
                    commands, discovered = [], []

                    def execute(argv, *args, **kwargs):
                        commands.append(list(map(str, argv)))
                        if argv[0] == 'xcrun':
                            return {}, '/selected/MacOSX.platform'
                        if str(argv[0]) == str(host):
                            selector = argv[argv.index('--filter') + 1]
                            row = next(row for row in rows if row['filter'] == selector)
                            label = row['displayName']
                            rendered = label if label.endswith('()') else '"' + label + '"'
                            suite = row['id'].split('/')[0]
                            title = driver.suite_label(row, suite)
                            err = loads(76, host, runtime, argv[2]) + transcript(
                                suite if title == suite else f'"{title}"', rendered)
                            out = ''
                            if row['kind'] == 'isolated parent and child':
                                out = child_capture(output, host, Path(argv[2]), runtime, kwargs['environment'])
                                if corrupt:
                                    out = out.replace('exit=0', 'exit=1')
                            if corrupt and sanitizer == 'address':
                                out = 'ERROR: AddressSanitizer: heap-buffer-overflow'
                            return command_record(output, args[1], 76, out, err)
                        return {}, ''

                    def discover(swift, flags, *args, **kwargs):
                        discovered.extend(flags)
                        return bin_path

                    argv = ['check_sanitizers.py', '--sanitizer', sanitizer, '--scratch-root', str(root / 'scratch'),
                            '--output', str(output), '--jobs', '2', *selection]
                    with patch.object(sys, 'argv', argv), patch.object(driver, 'find_swift', return_value='/swift'), \
                            patch.object(driver, 'run', side_effect=execute), \
                            patch.object(driver, 'resolve_bin_path', side_effect=discover), \
                            patch.object(driver, 'find_test_bundles', return_value=bundles) as find_bundles, \
                            patch.object(driver, 'retain_artifacts', return_value=[]), \
                            patch.object(driver, 'sanitizer_host_environment', return_value=(host, runtime, env)):
                        if corrupt:
                            with self.assertRaisesRegex(ValueError, 'Sanitizer or child failure|parent capture mismatch'):
                                driver.main()
                            self.assertFalse((output / 'result.json').exists())
                            self.assertTrue((output / 'body-000.stderr').is_file())
                            continue
                        driver.main()
                    build = commands[0]
                    self.assertEqual(build[build.index('--configuration') + 1], configuration)
                    self.assertEqual(discovered[discovered.index('--configuration') + 1], configuration)
                    self.assertEqual(build[3:-1], list(map(str, discovered)))
                    self.assertEqual('-enable-testing' in build, configuration == 'release')
                    if configuration == 'release':
                        self.assertEqual(build[build.index('-enable-testing') - 1], '-Xswiftc')
                    find_bundles.assert_called_once()
                    self.assertEqual(find_bundles.call_args.args[0], bin_path)
                    bodies = [argv for argv in commands if argv[0] == str(host)]
                    self.assertEqual(len(bodies), len(rows))
                    for argv in bodies:
                        self.assertIn(Path(argv[2]), bundles.values())
                        self.assertEqual(argv[2], argv[-3])
                    result = json.loads((output / 'result.json').read_text())
                    self.assertEqual(bool(result['q03Child']), sanitizer == 'thread')
                    self.assertEqual(result['configuration'], configuration)
                    self.assertEqual(result['binPath'], str(bin_path))
                    self.assertEqual({v['path'] for v in result['loadedBundles'].values()},
                                     {str(bundle) for bundle in bundles.values()})

    def test_invalid_configuration_rejects_before_any_build_or_output(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = ['check_sanitizers.py', '--sanitizer', 'address', '--scratch-root', str(root / 'scratch'),
                    '--output', str(root / 'output'), '--configuration', 'Release']
            diagnostic = StringIO()
            with patch.object(sys, 'argv', argv), patch.object(driver, 'find_swift') as lookup, \
                    redirect_stderr(diagnostic):
                with self.assertRaises(SystemExit) as error:
                    driver.main()
            self.assertIn("argument --configuration: invalid choice: 'Release'", diagnostic.getvalue())
            self.assertEqual(error.exception.code, 2)
            lookup.assert_not_called()
            self.assertFalse((root / 'output').exists())


if __name__ == '__main__':
    unittest.main()
