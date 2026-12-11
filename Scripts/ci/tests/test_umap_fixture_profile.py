"""Bind the ordinary Swift literals and comparison inventory to the frozen profile."""
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
import umap_reference as ref
from swift_lexing import _mask, _Scopes

ROOT = CI.parents[1]
FIXTURES = ROOT / 'Tests/ComprehensiveTests'


def words(items):
    return [int(item.strip(), 0) for item in items.split(',') if item.strip()]


def calls(source):
    return [(name, float(tolerance)) for tolerance, name in
            re.findall(r'tolerance:\s*([\deE.+-]+),\s*caseID:\s*"(.+)"\)\s*$', source, re.M)]


def selector_loop(source, name):
    headers = {
        'metric': (r'\bfor\s+metric\s*:\s*KNNGraph\s*\.\s*Metric\s*\?', r'\[([^]]*)\]'),
        'graph': (r'\bfor\s*\(\s*entry\s*,\s*graph\s*\)', r'\[([^]]*)\]\s*\.\s*enumerated\s*\(\s*\)'),
    }
    binding, sequence = headers[name]
    code = _mask(source)
    bindings = list(re.finditer(binding + r'\s+in\s*', code))
    header = re.compile(sequence + r'\s*\{').match(code, bindings[0].end()) if len(bindings) == 1 else None
    if not header:
        raise ValueError(f'expected one unfiltered {name} selector loop')
    return header


def compilation_paths(body):
    """Expand a Swift function's conditional branches, including the implicit empty else."""
    paths = ['']
    stack = []
    for line in _mask(body).splitlines():
        directive = re.match(r'\s*#(if|elseif|else|endif)\b', line)
        if not directive:
            tokens = ''.join(line.split())
            paths = [path + tokens for path in paths]
        elif directive[1] == 'if':
            stack.append((paths, [], False))
            paths = ['']
        elif directive[1] in ('elseif', 'else'):
            prefix, finished, _ = stack[-1]
            stack[-1] = (prefix, finished + paths, directive[1] == 'else')
            paths = ['']
        else:
            prefix, finished, has_else = stack.pop()
            alternatives = set(finished + paths + ([] if has_else else ['']))
            paths = [start + branch for start in prefix for branch in alternatives]
    if stack:
        raise ValueError('unterminated Swift build condition in optimizer')
    return paths


def swift_cases(fixtures=FIXTURES):
    progress = (fixtures / 'UMAPProgressReferenceTests.swift').read_text()
    definitions = (fixtures / 'UMAPProgressFixtures.swift').read_text()
    graph = (fixtures / 'KNNMetricTests.swift').read_text()
    curve = (fixtures / 'UMAPPublicCurveTests.swift').read_text()
    inventory = {}

    def add(call, expected, **values):
        name, tolerance = call
        for variable, value in values.items():
            name = name.replace(r'\(' + variable + ')', str(value))
        if '\\' in name or name in inventory:
            raise ValueError(f'unexpanded or duplicate Swift case: {name}')
        inventory[name] = (expected, tolerance)

    progress_call, = calls(progress)
    progress_words = {key: words(array) for key, array in re.findall(r'"([\w-]+)":\s*\[([^]]+)\]', progress)}
    routes = re.search(r'enum Route:[^{]+\{\s*case ([\w, ]+)', definitions)[1].split(', ')
    dimensions = words(re.search(r'Route\.allCases,\s*\[([^]]+)\]', progress)[1])
    default = re.search(r'default: prefix = "(\w+)"', progress)[1]
    prefixes = {route.strip(' .'): prefix for group, prefix in re.findall(r'case ([.\w, ]+): prefix = "(\w+)"', progress)
                for route in group.split(',')}
    metric_loop = selector_loop(progress, 'metric')
    selectors = [{'nil': 'legacy', '.euclidean': 'explicit'}[metric.strip()]
                 for metric in metric_loop[1].split(',') if metric.strip()]
    for route in routes:
        for dimension in dimensions:
            expected = progress_words[f'{prefixes.get(route, default)}-{dimension}']
            for selector in selectors:
                add(progress_call, expected, route=route, dimensions=dimension,
                    **{'metric == nil ? "legacy" : "explicit"': selector})

    graph_call, = calls(graph)
    distances = words(re.search(r'let expected: \[UInt32\] = \[([^]]+)\]', graph)[1])
    graph_loop = selector_loop(graph, 'graph')
    for index, entry in enumerate(re.split(r'\)\s*,', graph_loop[1].strip().removesuffix(')'))):
        arguments = re.fullmatch(r'\s*try\s+KNNGraph\s*\.\s*bruteForce\s*\(\s*values\s*,\s*neighbors\s*:\s*3'
                                 r'\s*(,\s*metric\s*:\s*\.euclidean)?\s*', entry)
        if not arguments or bool(arguments[1]) != (index != 0):
            raise ValueError('compact graph overload disagrees with the enumerated case ID')
        selector = 'legacy' if index == 0 else 'explicit'
        add(graph_call, distances, **{'entry == 0 ? "legacy" : "explicit"': selector})

    coefficient_call, curve_call = calls(curve)
    add(coefficient_call, words(re.search(r'words: \[([^]]+)\]', curve)[1]))
    entries = re.findall(r'\("(\w+)", \w+Result\)', curve)
    dimensions, flags = re.search(r'@Test\(arguments: \[([^]]+)\], \[([^]]+)\]\)', curve).groups()
    layouts = {(d, flag): words(array) for d, flag, array in
               re.findall(r'case \((\d+), (true|false)\):\s*expected = \[([^]]+)\]', curve)}
    for dimension in dimensions.split(', '):
        for flag in flags.split(', '):
            for entry in entries:
                add(curve_call, layouts[dimension, flag], dimensions=dimension, usesDefaultCurve=flag, entryPoint=entry)
    return inventory


class FixtureProfileTests(unittest.TestCase):
    def test_ordinary_inventory_loses_only_the_removed_selector_legs(self):
        cases = set(ref.load_profile()['cases'])
        for filename, selector, explicit, condition, missing in [
            ('UMAPProgressReferenceTests.swift', 'metric', r',\s*\.euclidean\s*(?=\])', 'metric == nil',
             {name for name in cases if name.startswith('progress-') and name.endswith('-explicit')}),
            ('KNNMetricTests.swift', 'graph', r',\s*try\s+KNNGraph[^\]]*?(?=\])', 'entry == 0', {'knn-explicit'}),
        ]:
            with self.subTest(fixture=filename), tempfile.TemporaryDirectory() as temp:
                fixtures = Path(temp)
                for name in ('UMAPProgressReferenceTests', 'UMAPProgressFixtures', 'KNNMetricTests', 'UMAPPublicCurveTests'):
                    shutil.copyfile(FIXTURES / (name + '.swift'), fixtures / (name + '.swift'))
                path = fixtures / filename
                source = path.read_text()
                loop = selector_loop(source, selector)
                header = source[loop.start():loop.end()]
                reduced, count = re.subn(explicit, '', header)
                self.assertEqual(count, 1)
                path.write_text(source[:loop.start()] + reduced + source[loop.end():])
                self.assertEqual(set(swift_cases(fixtures)), cases - missing)
                path.write_text(source[:loop.end() - 1] + ' where ' + condition + ' ' + source[loop.end() - 1:])
                with self.assertRaisesRegex(ValueError, 'selector loop'):
                    swift_cases(fixtures)

    def test_conditional_pruning_guard_cannot_witness_every_build(self):
        source = (ROOT / 'Sources/VectorCore/ManifoldLearning/UMAP.swift').read_text()
        guard = 'guard weight > 0, Double(weight) >= pruneBelow else { continue }'
        self.assertEqual(source.count(guard), 1)
        for condition in ('DEBUG', '!DEBUG'):
            conditional = f'#if {condition}\n{guard}\n#else\nguard weight > 0 else {{ continue }}\n#endif'
            with self.subTest(condition=condition), patch.object(Path, 'read_text', return_value=source.replace(guard, conditional)):
                with self.assertRaises(AssertionError):
                    self.test_positive_pruning_witness_uses_the_optimizer_cutoff()
        both = f'#if DEBUG\n{guard}\n#else\n{guard}\n#endif'
        with patch.object(Path, 'read_text', return_value=source.replace(guard, both)):
            self.test_positive_pruning_witness_uses_the_optimizer_cutoff()

    def test_profile_matches_swift_words_budgets_and_case_names(self):
        profile = ref.load_profile()
        inventory = swift_cases()
        expected = {name: (profile['words'][case['reference']], case['tolerance'])
                    for name, case in profile['cases'].items()}
        self.assertEqual(set(profile['words']), {case['reference'] for case in profile['cases'].values()})
        self.assertEqual(inventory.keys(), expected.keys())
        for name, row in inventory.items():
            with self.subTest(case=name):
                self.assertEqual(row, expected[name])

    def test_profile_requires_every_measured_host_field(self):
        with patch.object(ref, 'command_text', return_value='measured'):
            self.assertEqual(set(ref.load_profile()['host']), set(ref.host_identity()))

    def test_profile_matches_the_three_documented_budgets(self):
        guide = ' '.join((ROOT / 'Docs/UMAP_Reference_Checks.md').read_text().split())
        budgets = re.search(r'absolute `([\deE.+-]+)` for layout coordinates, `([\deE.+-]+)` for the compact '
                            r'six-dimensional graph-distance fixture, and `([\deE.+-]+)` for the default coefficient pair', guide)
        self.assertIsNotNone(budgets)
        layout, graph, coefficient = map(float, budgets.groups())
        for name, case in ref.load_profile()['cases'].items():
            expected = coefficient if name == 'default-coefficients' else graph if name.startswith('knn-') else layout
            self.assertEqual(case['tolerance'], expected, name)

    def test_positive_pruning_witness_uses_the_optimizer_cutoff(self):
        # Dropping a positive edge below this cutoff is invisible in coordinates:
        # its first sampling interval already exceeds the epoch count. Keep the
        # cutoff used by graphControlCrossesBlocksAndPrunesPositiveEdges bound to
        # the actual scheduling gate, which has no public edge-count observation.
        source = (ROOT / 'Sources/VectorCore/ManifoldLearning/UMAP.swift').read_text()
        optimizer, = [source[start:end] for name, start, end in _Scopes(source).bodies() if name == 'optimize']
        for tokens in compilation_paths(optimizer):
            self.assertIn('guardmaxWeight>0else{return}letpruneBelow=parameters.epochs>10?Double(maxWeight)/Double(parameters.epochs):0', tokens)
            self.assertIn('forein0..<edges.count{letweight=edges.weights[e]'
                          'guardweight>0,Double(weight)>=pruneBelowelse{continue}letinterval=Double(maxWeight)/Double(weight)', tokens)
