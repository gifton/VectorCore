#!/usr/bin/env python3
"""Build instrumented tests and execute each pinned valid body in a bounded process.

The Q03 parent has the specifically approved outer budget for its own 45-second
instrumented child; all other test executions have a 15-second deadline.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil

from archived_evidence import parse as parse_json
from check_ci_contracts import sanitizer_manifest
from swiftpm_products import (BUILD_SYSTEMS, build_system_flags, check_no_rebuild, find_swift,
                              find_test_bundles, resolve_bin_path, target_of_filter)
from v03_process import retain_artifacts, run, sha, test_environment, write_json

ROOT = Path(__file__).resolve().parents[2]
Q03_PARENT = 'FP16DiagnosticsBoundaryTests/isolatedConcurrency'
Q03_CHILD = 'FP16DiagnosticsBoundaryTests/childProbe'
Q03_MARKERS = ['Q03_BODY_BEGIN concurrency', 'Q03_WORKERS_JOINED completedLoops=[2000, 2000, 2000, 2000, 2000, 2000]',
               'Q03_STABLE_TOTALS_JOINED', 'Q03_ATOMIC_BATCHES_JOINED', 'Q03_RESULT concurrency', 'Q03_BODY_END concurrency']


def sanitizer_host_environment(swift, platform, sanitizer, environment):
    """Select one toolchain runtime and the direct helper (DirectSanitizerHostTests)."""
    toolchain = Path(swift).resolve().parents[1]
    host = toolchain / 'libexec/swift/pm/swiftpm-testing-helper'
    if not host.is_file():
        raise ValueError('SwiftPM test host is unavailable')
    short = {'address': 'asan', 'thread': 'tsan'}[sanitizer]
    # Version-directory and file aliases must not count as distinct images
    # (test_alias_paths_select_one_canonical_runtime_for_each_sanitizer).
    runtimes = sorted({path.resolve(strict=True) for path in (toolchain / 'lib/clang').glob(
        '*/lib/darwin/libclang_rt.' + short + '_osx_dynamic.dylib')})
    if len(runtimes) != 1:
        raise ValueError('Expected exactly one selected-toolchain sanitizer runtime: ' + str(runtimes))
    child = dict(environment)
    child['DYLD_INSERT_LIBRARIES'] = str(runtimes[0])
    child['DYLD_PRINT_LIBRARIES'] = '1'
    # The aggregate bundle also imports XCTest; both Testing and XCTest support libraries
    # must be discoverable when the helper is invoked without SwiftPM's launcher.
    child['DYLD_LIBRARY_PATH'] = ':'.join(map(str, [toolchain / 'lib/swift/macosx/testing',
        toolchain / 'lib/swift/macosx', Path(platform) / 'Developer/usr/lib']))
    child['DYLD_FRAMEWORK_PATH'] = ':'.join(map(str, [
        Path(platform) / 'Developer/Library/Frameworks',
        Path(platform) / 'Developer/Library/PrivateFrameworks']))
    return host, runtimes[0], child


def sanitizer_test_command(host, bundle, selector):
    return list(map(str, [host, '--test-bundle-path', bundle, '--filter', selector,
                          bundle, '--testing-library', 'swift-testing']))


# Project lifecycle events (VerifyBodyTests), leaving version banners and debug output alone.
EVENT = re.compile(r'^(?:[^\w\s]+\s+)?(?:(?:Test|Suite)\s|Executed \d+ tests?\b|Issue recorded\b|skipped\b|cancelled\b|Q03_)')
REBUILD = re.compile(
    r'^\s*(?:\[\s*\d+/\s*\d+\]\s*)?(?:Building for (?:debugging|production)|Build complete|'
    r'Compile(?:C|Swift\w*)?|Compiling|Link(?:ing)?|Ld|Emitting module|Swift(?:Compile|EmitModule|Driver))\b',
    re.M)
DETECTOR = r'(?:Address|Leak|Thread|Memory|UndefinedBehavior)Sanitizer'
SANITIZER_FAILURE = re.compile(
    rf'(?:WARNING|ERROR|FATAL|SUMMARY):\s*{DETECTOR}\b|{DETECTOR}(?:\s*:| CHECK failed| reported\b)'
    r'|runtime error:|CHILD_PROBE_NESTED_LAUNCH_REFUSED')
LOAD = re.compile(r'dyld\[(\d+)\]:\s*<[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}>\s+(/.+)')
SANITIZER_IMAGE = re.compile(r'/libclang_rt\.\w*san\w*\.dylib$')


def suite_label(row, suite):
    # The manifest names the type, but a quoted @Suite title can replace
    # it in the transcript. Match only the declarations used by these rows.
    if 'source' not in row:
        return suite
    declarations = re.findall(r'^@Suite(?:\("([^"\n]+)"(?:,[^\n]*)?\))?\s+struct\s+' + re.escape(suite) + r'\b',
                              (ROOT / row['source']).read_text(), re.M)
    if len(declarations) != 1:
        raise ValueError('Missing or ambiguous sanitizer suite declaration: ' + suite)
    return declarations[0] or suite


def event_name(label, identity):
    if label == identity:
        return re.escape(identity)
    return re.escape('"' + label + '"') + r"(?: \(aka '" + re.escape(identity) + r"'\))?"


def verify_body(row, log, *other_streams, markers=()):
    """Require one ordered Swift Testing lifecycle in one stream, checking all streams for conflicts."""
    suite, method = row['id'].split('/')
    owner = 'Suite ' + event_name(suite_label(row, suite), suite)
    body = 'Test ' + event_name(row['displayName'], method + '()')
    # Swift Testing can use SF Symbols on macOS or Unicode on other consoles.
    start = r'(?:[◇\U00100000-\U0010fffd][\ufe0e\ufe0f]?\s+)?'
    passed = r'(?:[✔\U00100000-\U0010fffd][\ufe0e\ufe0f]?\s+)?'
    duration = r' passed after \d+(?:\.\d+)?(?: seconds?|s)\.?'
    expected = [start + r'Test run started\.', start + owner + r' started\.', start + body + r' started\.',
                *map(re.escape, markers), passed + body + duration, passed + owner + duration,
                passed + r'Test run with 1 test(?: in 1 suite)?' + duration]
    found = False
    for stream in (log, *other_streams):
        text = re.sub(r'\x1b\[[0-9;]*m', '', stream)
        check_no_rebuild(text, row['id'])
        if REBUILD.search(text):
            raise ValueError('Test invocation rebuilt products: ' + row['id'])
        if SANITIZER_FAILURE.search(text):
            raise ValueError('Sanitizer or child failure: ' + row['id'])
        if row['id'] != Q03_PARENT and re.search(r'^\s*Q03 ', text, re.M):
            raise ValueError('Unexpected Q03 child capture: ' + row['id'])
        events = [line for line in text.splitlines() if EVENT.match(line.lstrip())]
        if not events:
            continue
        if found or len(events) != len(expected):
            raise ValueError('Missing or extra test events or markers: ' + row['id'])
        for pattern, line in zip(expected, events):
            if not line.lstrip().startswith('Q03_'):
                line = line.strip()
            if not re.fullmatch(pattern, line):
                raise ValueError(f'Unexpected event for {row["id"]}: {line}')
        found = True
    if not found:
        raise ValueError('Missing test execution: ' + row['id'])


def verify_loads(log, pid, host, bundle, runtime):
    """Check dyld PID, record shape and image paths. UUIDs are not compared with Mach-O slices."""
    if type(pid) is not int or pid <= 0:
        raise ValueError('Missing launched PID')
    expected = {spelling: path for path in (host, bundle, runtime) for spelling in (str(path), str(path.resolve()))}
    missing = {host, bundle, runtime}
    for line in log.splitlines():
        line = line.strip()
        if not line.startswith('dyld['):
            continue
        load = LOAD.fullmatch(line)
        if not load:
            # dyld also reports delayed loads and interposing tuples.
            if re.match(r'dyld\[[^]]+\]:\s*[</]', line) and SANITIZER_IMAGE.search(line):
                raise ValueError('Malformed dyld sanitizer load: ' + line)
            continue
        if load[1] != str(pid):
            raise ValueError('Unexpected dyld PID: ' + load[1])
        path = expected.get(load[2])
        if path is not None:
            if path not in missing:
                raise ValueError('Duplicate dyld load: ' + load[2])
            missing.remove(path)
        elif SANITIZER_IMAGE.search(load[2]):
            raise ValueError('Unexpected sanitizer runtime: ' + load[2])
    if missing:
        raise ValueError(f'Missing dyld loads for PID {pid}: ' + ', '.join(sorted(map(str, missing))))


def checked_log(path, digest, *, errors='strict'):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Log digest mismatch: ' + str(path))
    return data.decode(errors=errors)


def verify_execution(row, record, host, bundle, runtime):
    # run() already checks exit and timeout. Its returned string joins the
    # two files without a separator, even for an unterminated last line.
    streams = [checked_log(record[key]['path'], record[key]['sha256'], errors='replace') for key in ('stdout', 'stderr')]
    verify_body(row, *streams)
    log = '\n'.join(streams)
    verify_loads(log, record['pid'], host, bundle, runtime)
    return log


def verify_q03(directory, host, bundle, runtime, environment, parent_pid, parent_log):
    records = list(directory.glob('Q03-child-*.json'))
    if len(records) != 1 or not records[0].match('Q03-child-concurrency-*.json'):
        raise ValueError('Expected exactly one actual Q03 child capture')
    record = records[0]
    capture = record.with_suffix('.log')
    if (list(directory.glob('Q03-child-*.log')) != [capture]
            or any(p.is_symlink() or not p.is_file() for p in (record, capture))):
        raise ValueError('Expected one local Q03 record/log pair')
    notice = f'Q03 child scenario=concurrency exit=0 timeout=false capture={capture}'
    if [line for line in parent_log.splitlines() if line.lstrip().startswith('Q03 ')] != [notice]:
        raise ValueError('Q03 parent capture mismatch')
    raw = record.read_bytes()
    data = parse_json(raw)
    if not isinstance(data, dict) or data.get('pid') == parent_pid:
        raise ValueError('Invalid Q03 child record or PID')
    # FP16DiagnosticsBoundaryTests records the filtered environment before
    # launchChildProbe and the returned argv without argv[0].
    expected_env = {key: environment[key] for key in ('TSAN_OPTIONS', 'DYLD_LIBRARY_PATH', 'DYLD_FRAMEWORK_PATH')}
    expected_env.update(Q03_SCENARIO='concurrency', Q03_TSAN='1', Q03_CHILD_LOG_DIR=str(directory),
                        DYLD_PRINT_LIBRARIES='1', DYLD_INSERT_LIBRARIES=str(runtime))
    expected = {
        'scenario': 'concurrency', 'timeout': False, 'cleaned': True, 'exit': 0, 'terminationReason': 1,
        'executionDeadlineSeconds': 45, 'cleanupDeadlineSeconds': 2, 'environment': expected_env,
        'host': str(host), 'hostSHA256': sha(host), 'loadedBundle': str(bundle), 'loadedBundleSHA256': sha(bundle),
        'arguments': ['--test-bundle-path', str(bundle), str(bundle), '--testing-library', 'swift-testing',
                      '--filter', Q03_CHILD],
        'log': str(capture),
    }
    for key, value in expected.items():
        if type(data.get(key)) is not type(value) or data[key] != value:
            raise ValueError('Q03 child mismatch: ' + key)
    log = checked_log(capture, data.get('logSHA256'))
    verify_body({'id': Q03_CHILD, 'displayName': 'childProbe()'}, log, markers=Q03_MARKERS)
    verify_loads(log, data.get('pid'), host, bundle, runtime)
    return {'record': str(record), 'sha256': hashlib.sha256(raw).hexdigest(), 'markers': Q03_MARKERS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sanitizer', choices=['address', 'thread'], required=True)
    parser.add_argument('--scratch-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--configuration', choices=['debug', 'release'], default='debug',
                        help='SwiftPM build configuration (default: debug).')
    parser.add_argument('--swift-build-system', choices=BUILD_SYSTEMS, default=None,
                        help='Pass --build-system to every swift invocation; default is the toolchain default.')
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6:
        raise ValueError('jobs must be in 1...6')
    rows = sanitizer_manifest(ROOT)['sanitizers'][args.sanitizer]
    isolated = [row['id'] for row in rows if row['kind'] == 'isolated parent and child']
    if isolated != ([Q03_PARENT] if args.sanitizer == 'thread' else []):
        raise ValueError('Unexpected isolated sanitizer selection')
    scratch = args.scratch_root.resolve() / args.sanitizer
    output = args.output.resolve()
    if scratch.exists() or output.exists():
        raise ValueError('Use fresh sanitizer scratch/output directories')
    output.mkdir(parents=True)
    env = test_environment()
    env['ASAN_OPTIONS'] = 'detect_leaks=0:halt_on_error=1'
    env['TSAN_OPTIONS'] = 'halt_on_error=1'
    flags = ['--configuration', args.configuration, '--jobs', args.jobs, '--scratch-path', scratch, '--sanitize', args.sanitizer,
             *build_system_flags(args.swift_build_system)]
    if args.configuration == 'release':
        # @testable imports require this with `swift build --build-tests` in Release;
        # SanitizerConfigurationTests pins the same flags for build and product discovery.
        flags += ['-Xswiftc', '-enable-testing']
    swift_path = find_swift(output, cwd=ROOT, environment=env)
    run([swift_path, 'build', '--build-tests', *flags, '--verbose'], output, 'build', cwd=ROOT, environment=env, timeout=1200)
    bin_path = resolve_bin_path(swift_path, flags, output, 'bin-path', cwd=ROOT, environment=env)
    targets = {row['id']: target_of_filter(row['filter']) for row in rows}
    bundles = find_test_bundles(bin_path, targets.values())
    artifacts = retain_artifacts(scratch, output / 'artifacts')
    write_json(output / 'artifacts.json', artifacts)
    _, platform = run(['xcrun', '--sdk', 'macosx', '--show-sdk-platform-path'], output, 'find-platform',
                      cwd=ROOT, environment=env, timeout=60)
    # Signed Swift.org 6.4.2 launchers strip DYLD_PRINT_LIBRARIES before the host starts
    # (Docs/reviews/2026-11-04-release-qualification/sanitizers.md). Execute that same helper
    # directly with the pinned bundle/filter and explicit runtime, retaining image proof below.
    host, runtime, env = sanitizer_host_environment(swift_path, platform.strip(), args.sanitizer, env)
    shutil.copy2(host, output / host.name)
    if args.sanitizer == 'thread':
        env['Q03_TSAN'] = '1'
        env['Q03_CHILD_LOG_DIR'] = str(output)
    completed = []
    q03 = None
    for index, row in enumerate(rows):
        bundle = bundles[targets[row['id']]]
        record, _ = run(sanitizer_test_command(host, bundle, row['filter']),
                        output, f'body-{index:03d}', cwd=ROOT, environment=env, timeout=row['deadlineSeconds'])
        log = verify_execution(row, record, host, bundle, runtime)
        if row['id'] == Q03_PARENT:
            q03 = verify_q03(output, host, bundle, runtime, env, record['pid'], log)
        completed.append({'id': row['id'], 'target': targets[row['id']], 'command': f'body-{index:03d}.json', 'kind': row['kind']})
    write_json(output / 'result.json', {'sanitizer': args.sanitizer, 'completed': completed,
               'manifestSHA256': sha(ROOT / 'Scripts/ci/sanitizer_bodies.json'), 'host': str(host), 'hostSHA256': sha(host),
               'configuration': args.configuration, 'buildSystem': args.swift_build_system or 'toolchain default', 'binPath': str(bin_path),
               'runtime': str(runtime), 'runtimeSHA256': sha(runtime), 'testLaunch': 'direct SwiftPM helper',
               'loadedBundles': {t: {'path': str(b), 'sha256': sha(b)} for t, b in bundles.items()}, 'q03Child': q03,
               'leakDetection': False, 'scope': 'Pinned valid bodies only; no whole-suite or hosted-CI claim.'})
    print('V03_SANITIZERS_COMPLETE', args.sanitizer, len(completed))


if __name__ == '__main__':
    main()
