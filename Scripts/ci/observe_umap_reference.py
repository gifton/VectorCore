#!/usr/bin/env python3
"""Require exact same-runner agreement and measure drift from historical words.

Runs unmodified alpha, retained accepted snapshot and current candidate through
an independent public-API fixture. A miss fails; this script cannot adjust budgets
or admit a new exact-reference profile.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import zipfile

import umap_reference as reference

CONTROL_FIXTURE = 'Tests/ComprehensiveTests/UMAPControlFixtures.swift'
CONTROL_POINTS = {'pca-sketch': 300, 'pruned-multiblock': 513}


PCA_SHAPES = {'exactSmall': (8, 6, 2), 'exactTall': (40, 10, 4), 'exactSquare': (12, 12, 11),
              'sketchTall': (300, 24, 2), 'sketchLarge': (600, 64, 5), 'sketchWide': (20, 64, 3),
              'uncentered': (300, 24, 3), 'noPower': (300, 24, 3)}


def compare_pca_cases(candidate, accepted, alpha):
    revisions = {'alpha': alpha, 'accepted': accepted, 'candidate': candidate}
    if any(set(cases) != set(PCA_SHAPES) for cases in revisions.values()):
        raise ValueError('direct PCA capture inventory mismatch')
    result = {'passed': True, 'cases': {}}
    for name, (rows, columns, count) in PCA_SHAPES.items():
        lengths = {field: rows * count for field in ('batch', 'single', 'oneShot.projected')}
        for prefix in ('fit', 'oneShot'):
            for field, length in [('mean', columns), ('components', count * columns), ('variance', count), ('ratio', count)]:
                lengths[f'{prefix}.{field}'] = length
        for label, cases in revisions.items():
            if set(cases[name]) != set(lengths):
                raise ValueError(f'{name} {label}: PCA field inventory mismatch')
            for field, length in lengths.items():
                words = cases[name][field]
                width, fraction = (64, 52) if field.endswith('.mean') else (32, 23)
                exponent = (1 << (width - fraction - 1)) - 1
                if not isinstance(words, list) or len(words) != length or any(
                        type(w) is not int or not 0 <= w < (1 << width) or ((w >> fraction) & exponent) == exponent
                        for w in words):
                    raise ValueError(f'{name} {label} {field}: expected {length} finite {width}-bit words')
        pairs = {}
        for label in ('candidate', 'accepted'):
            fields = {}
            for field, baseline in alpha[name].items():
                sample = revisions[label][name][field]
                mismatches = [i for i, pair in enumerate(zip(sample, baseline)) if pair[0] != pair[1]]
                fields[field] = {'words': len(baseline), 'different': len(mismatches),
                                 'firstDifference': mismatches[0] if mismatches else None}
            passed = all(row['different'] == 0 for row in fields.values())
            pairs[label] = {'passed': passed, 'fields': fields}
            result['passed'] &= passed
        result['cases'][name] = pairs
    return result


def decode_word(word):
    if type(word) is not int or not 0 <= word <= 0xffffffff:
        raise ValueError('invalid Float word')
    value = struct.unpack('>f', struct.pack('>I', word))[0]
    if not math.isfinite(value):
        raise ValueError('nonfinite reference/candidate')
    return value


def ordered_word(word):
    return (~word & 0xffffffff) if word & 0x80000000 else word | 0x80000000


def deviation(actual, expected, *, index_by_ulp=False):
    if not actual or len(actual) != len(expected):
        raise ValueError('reference/candidate shape mismatch')
    errors = [abs(decode_word(a) - decode_word(b)) for a, b in zip(actual, expected)]
    ulps = [abs(ordered_word(a) - ordered_word(b)) for a, b in zip(actual, expected)]
    ranking = ulps if index_by_ulp else errors
    return {'maxAbsolute': max(errors), 'maxULP': max(ulps),
            'worstIndex': max(range(len(ranking)), key=ranking.__getitem__)}


def compare(candidate, control, profile):
    wanted = set(profile['cases'])
    if set(candidate['cases']) != wanted or set(control['cases']) != wanted:
        raise ValueError('capture inventory mismatch')
    result = {'passed': True, 'cases': {}, 'structureMatches': True}
    for field in ('rowOffsets', 'neighborIndices'):
        if candidate[field] != profile[field] or control[field] != profile[field]:
            result['structureMatches'] = result['passed'] = False
    for name, case in profile['cases'].items():
        historical = deviation(candidate['cases'][name], profile['words'][case['reference']])
        paired = deviation(candidate['cases'][name], control['cases'][name], index_by_ulp=True)
        passed = historical['maxAbsolute'] <= case['tolerance'] and paired['maxULP'] == 0
        result['cases'][name] = {'historical': historical, 'sameRunner': paired,
                                 'ceiling': case['tolerance'], 'passed': passed}
        result['passed'] &= passed
    return result


def compare_control_cases(candidate, accepted, alpha):
    revisions = {'alpha': alpha, 'candidate': candidate, 'accepted': accepted}
    if any(cases.keys() != CONTROL_POINTS.keys() for cases in revisions.values()):
        raise ValueError('control-only capture inventory mismatch')
    result = {'passed': True, 'cases': {}}
    for name, points in CONTROL_POINTS.items():
        lengths = {'coordinates': points * 2, 'distances': points * 15,
                   'neighborIndices': points * 15, 'rowOffsets': points + 1}
        for label, cases in revisions.items():
            for field, count in lengths.items():
                values = cases[name].get(field)
                if not isinstance(values, list) or len(values) != count:
                    raise ValueError(f'{name} {label} {field}: expected {count} entries')
        baseline = alpha[name]
        rows = {}
        for label, sample in [('candidate', candidate[name]), ('accepted', accepted[name])]:
            coordinates = deviation(sample['coordinates'], baseline['coordinates'], index_by_ulp=True)
            distances = deviation(sample['distances'], baseline['distances'], index_by_ulp=True)
            structure = all(sample[key] == baseline[key] for key in ('rowOffsets', 'neighborIndices'))
            passed = coordinates['maxULP'] == distances['maxULP'] == 0 and structure
            rows[label] = {'coordinates': coordinates, 'distances': distances,
                           'structureMatches': structure, 'passed': passed}
            result['passed'] &= passed
        result['cases'][name] = rows
    return result


def checkout_revision(revision, output):
    # Fetch only a missing pinned commit. Preserve the working tree and branch stack.
    exists = subprocess.run(['git', 'cat-file', '-e', revision + '^{commit}'], cwd=reference.ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    if exists.returncode:
        subprocess.run(['git', 'fetch', '--no-tags', 'origin', revision], cwd=reference.ROOT, check=True, timeout=180)
    observed = reference.command_text(['git', 'rev-parse', revision + '^{commit}'])
    if observed != revision:
        raise ValueError('pinned reference revision mismatch')
    output.mkdir(parents=True)
    archive = output.parent / (output.parent.name + '.zip')
    subprocess.run(['git', 'archive', '--format=zip', '--output', str(archive), revision],
                   cwd=reference.ROOT, check=True, timeout=120)
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(output)
    return output


def capture(dependency, label, configuration, output, modern):
    client = output / label
    (client / 'Sources/Capture').mkdir(parents=True)
    defines = '[.define("VECTORCORE_CURRENT_API")]' if modern else '[.define("VECTORCORE_ALPHA_API")]'
    manifest = ('// swift-tools-version: 6.0\nimport PackageDescription\n'
                'let package = Package(name: "UMAPReferenceCapture", platforms: [.macOS(.v14)],\n'
                'dependencies: [.package(name: "VectorCore", path: ' + json.dumps(str(dependency)) + ')],\n'
                'targets: [.executableTarget(name: "Capture", dependencies: [.product(name: "VectorCore", '
                'package: "VectorCore")], swiftSettings: ' + defines + ')])\n')
    (client / 'Package.swift').write_text(manifest)
    fixtures = reference.ROOT / 'Scripts/ci/fixtures/umap-reference'
    shutil.copyfile(fixtures / 'LegacyCapture.swift', client / 'Sources/Capture/main.swift')
    shutil.copyfile(reference.ROOT / CONTROL_FIXTURE, client / 'Sources/Capture/UMAPControlFixtures.swift')
    shutil.copyfile(reference.ROOT / 'Tests/ComprehensiveTests/PCAControlFixtures.swift', client / 'Sources/Capture/PCAControlFixtures.swift')
    reference_client = 'Scripts/ci/fixtures/compile-contracts/AlphaFunctionReferences.swift'
    shutil.copyfile(reference.ROOT / reference_client, client / 'Sources/Capture/AlphaFunctionReferences.swift')
    if modern:
        shutil.copyfile(fixtures / 'CurveCapture.swift', client / 'Sources/Capture/CurveCapture.swift')
    env = reference.test_environment(os.environ, {}, output)
    env.pop('VECTORCORE_UMAP_CHECK_BASELINE_BITS')
    env.pop('VECTORCORE_UMAP_REFERENCE_CONTEXT')
    command = ['swift', 'build', '--package-path', str(client), '-c', configuration, '--jobs', '3']
    print(f'Capturing {label} ({configuration})', flush=True)
    if reference.bounded_run(command, output / (label + '-build.log'), env=env):
        raise ValueError(label + ' did not build unchanged')
    binary_dir = reference.command_text(command + ['--show-bin-path'])
    records = []
    for attempt in range(2):
        log = output / f'{label}-run-{attempt}.log'
        if reference.bounded_run([str(Path(binary_dir) / 'Capture')], log, env=env, timeout=60):
            raise ValueError(label + ' capture process failed')
        rows = [line.removeprefix('UMAP_CAPTURE_JSON ') for line in log.read_text().splitlines()
                if line.startswith('UMAP_CAPTURE_JSON ')]
        if len(rows) != 1:
            raise ValueError(label + ' capture marker missing or duplicated')
        records.append(json.loads(rows[0]))
    # JSON booleans and integral floats compare equal to integers in Python.
    encoded = [json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False) for record in records]
    if encoded[0] != encoded[1]:
        raise ValueError(label + ' is not repeatable across fresh processes')
    (output / (label + '.json')).write_text(json.dumps(records[0], indent=2) + '\n')
    return records[0]


def alpha_control(alpha, accepted, profile):
    # Alpha legacy routes anchor both default and explicit Euclidean candidates.
    result = dict(alpha, cases={})
    expected_alpha = {name.replace('-explicit', '-legacy') for name in profile['cases']
                      if name != 'default-coefficients'}
    if set(alpha['cases']) != expected_alpha or set(accepted['cases']) != set(profile['cases']):
        raise ValueError('independent control inventory mismatch')
    for name in profile['cases']:
        result['cases'][name] = (accepted['cases'][name] if name == 'default-coefficients'
                                 else alpha['cases'][name.replace('-explicit', '-legacy')])
    return result


def markdown(report):
    lines = ['| Case | Max abs vs historical | Max abs vs same-runner control | Max ULP vs same-runner control | Worst historical index | Worst same-runner ULP index | Result |',
             '|---|---:|---:|---:|---:|---:|---|']
    for name, row in report['comparison']['cases'].items():
        lines.append(f"| {name} | {row['historical']['maxAbsolute']:.9g} | {row['sameRunner']['maxAbsolute']:.9g} | "
                     f"{row['sameRunner']['maxULP']} | {row['historical']['worstIndex']} | "
                     f"{row['sameRunner']['worstIndex']} | {'pass' if row['passed'] else 'FAIL'} |")
    lines += ['', 'Discrete graph structure: ' + ('pass' if report['comparison']['structureMatches'] else 'FAIL'),
              'The coefficient control uses the retained public-API snapshot; all graph/layout controls use the alpha.']
    if 'controlOnly' in report:
        lines += ['', '| Control-only case | Revision vs alpha | Max coordinate ULP | Worst coordinate index | Max distance ULP | Worst distance index | Graph structure | Result |',
                  '|---|---|---:|---:|---:|---:|---|---|']
        for name, revisions in report['controlOnly']['cases'].items():
            for label, row in revisions.items():
                lines.append(f"| {name} | {label} | {row['coordinates']['maxULP']} | {row['coordinates']['worstIndex']} | "
                             f"{row['distances']['maxULP']} | {row['distances']['worstIndex']} | "
                             f"{'pass' if row['structureMatches'] else 'FAIL'} | {'pass' if row['passed'] else 'FAIL'} |")
    if 'pca' in report:
        lines += ['', '| Direct PCA | Revision vs alpha | Different words | Compared words | Result |',
                  '|---|---|---:|---:|---|']
        for name, pairs in report['pca']['cases'].items():
            for label, row in pairs.items():
                fields = row['fields'].values()
                lines.append(f"| {name} | {label} | {sum(f['different'] for f in fields)} | "
                             f"{sum(f['words'] for f in fields)} | {'pass' if row['passed'] else 'FAIL'} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', required=True, choices=['debug', 'release'])
    parser.add_argument('--output', required=True, type=Path, help='new scratch/evidence directory')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile = reference.load_profile()
    report = {'schema': 1, 'passed': False, 'configuration': args.configuration, 'profile': profile['id'],
              'alphaRevision': profile['alphaRevision'], 'acceptedRevision': profile['acceptedRevision']}
    try:
        report['host'] = reference.host_identity()
        report['source'] = reference.source_identity()
        report['profileSHA256'] = hashlib.sha256(reference.PROFILE.read_bytes()).hexdigest()
        report['clientSHA256'] = reference.digest_files(reference.ROOT, [
            'Scripts/ci/fixtures/umap-reference/LegacyCapture.swift', 'Scripts/ci/fixtures/umap-reference/CurveCapture.swift',
            CONTROL_FIXTURE, 'Tests/ComprehensiveTests/PCAControlFixtures.swift',
            'Scripts/ci/fixtures/compile-contracts/AlphaFunctionReferences.swift'])
        alpha = checkout_revision(profile['alphaRevision'], output / 'alpha-source/VectorCore')
        accepted = checkout_revision(profile['acceptedRevision'], output / 'accepted-source/VectorCore')
        old = capture(alpha, 'alpha', args.configuration, output, False)
        prior = capture(accepted, 'accepted', args.configuration, output, True)
        current = capture(reference.ROOT, 'candidate', args.configuration, output, True)
        report['providers'] = {key: value['provider'] for key, value in [('alpha', old), ('accepted', prior), ('candidate', current)]}
        if len(set(report['providers'].values())) != 1:
            raise ValueError('reference/candidate provider mismatch')
        report['comparison'] = compare(current, alpha_control(old, prior, profile), profile)
        report['controlOnly'] = compare_control_cases(current['controlOnly'], prior['controlOnly'], old['controlOnly'])
        report['pca'] = compare_pca_cases(current['pca'], prior['pca'], old['pca'])
        report['passed'] = all(report[key]['passed'] for key in ('comparison', 'controlOnly', 'pca'))
        if reference.source_identity() != report['source']:
            raise ValueError('source or harness changed during observation')
        (output / 'deviations.md').write_text(markdown(report))
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        report['passed'] = False
        report['error'] = str(error)
    finally:
        (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['passed']:
        raise SystemExit('UMAP observation failed: ' + report.get('error', 'reference comparison failed (see deviations.md)'))
    frozen = len(report['comparison']['cases'])
    controls = len(report['controlOnly']['cases']) + len(report['pca']['cases'])
    print(f"{frozen} frozen case{'s' if frozen != 1 else ''} passed the historical budgets and exact controls. "
          f"{controls} control-only cases matched the alpha for both revisions. Each capture ran twice.", flush=True)


if __name__ == '__main__':
    main()
