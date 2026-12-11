"""Numerical budgets are chosen before CI measurements, never widened by them."""
from copy import deepcopy
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch
from umap_observation_fixture import control_rows, pca_rows

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))


def word(value):
    return struct.unpack('>I', struct.pack('>f', value))[0]


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((CI / 'observe_umap_reference.py').exists(), 'tracked observation comparator is missing')
        self.module = __import__('observe_umap_reference')
        self.profile = {'cases': {'case': {'reference': 'gold', 'tolerance': 1e-4}},
                        'words': {'gold': [word(1), word(-2)]}, 'rowOffsets': [0, 1, 2],
                        'neighborIndices': [1, 0]}
        self.capture = {'cases': {'case': [word(1), word(-2)]},
                        'rowOffsets': [0, 1, 2], 'neighborIndices': [1, 0]}

    def compare(self, candidate=None, reference=None):
        return self.module.compare(candidate or self.capture, reference or self.capture, self.profile)

    def test_zero_deviation_reports_all_cases(self):
        report = self.compare()
        self.assertTrue(report['passed'])
        self.assertEqual(report['cases']['case']['historical']['maxAbsolute'], 0)
        self.assertEqual(report['cases']['case']['sameRunner']['maxAbsolute'], 0)

    def test_sub_budget_difference_reports_actual_maximum(self):
        changed = deepcopy(self.capture)
        changed['cases']['case'][1] = word(-2 + 0.00005)
        report = self.compare(changed, changed)
        self.assertTrue(report['passed'])
        deviation = report['cases']['case']['historical']
        self.assertGreater(deviation['maxAbsolute'], 0.000049)
        self.assertLess(deviation['maxAbsolute'], 0.000051)
        self.assertEqual(deviation['worstIndex'], 1)
        self.assertGreater(deviation['maxULP'], 0)

    def test_route_miss_fails_and_retains_measured_difference(self):
        changed = deepcopy(self.capture)
        changed['cases']['case'][0] = word(1.001)
        report = self.compare(changed)
        self.assertFalse(report['passed'])
        self.assertGreater(report['cases']['case']['historical']['maxAbsolute'], 1e-4)

    def test_missing_or_extra_cases_are_not_silently_omitted(self):
        for candidate in ({'cases': {}, 'rowOffsets': [0, 1, 2], 'neighborIndices': [1, 0]},
                          dict(self.capture, cases=dict(self.capture['cases'], extra=[word(0)]))):
            with self.assertRaisesRegex(ValueError, 'inventory'):
                self.compare(candidate)

    def test_shape_change_is_failure(self):
        changed = deepcopy(self.capture)
        changed['cases']['case'].pop()
        with self.assertRaisesRegex(ValueError, 'shape'):
            self.compare(changed)

    def test_nonfinite_or_invalid_words_are_rejected(self):
        for value in [0x7f800000, 0x7fc00000, -1, 2**32, True]:
            changed = deepcopy(self.capture)
            changed['cases']['case'][0] = value
            with self.assertRaises(ValueError):
                self.compare(changed)

    def test_discrete_identity_is_required(self):
        for field in ['rowOffsets', 'neighborIndices']:
            changed = deepcopy(self.capture)
            changed[field][0] += 1
            self.assertFalse(self.compare(changed)['passed'])

    def test_same_runner_control_distinguishes_environment_from_drift(self):
        changed = deepcopy(self.capture)
        changed['cases']['case'][0] = word(1.001)
        report = self.compare(changed, changed)
        self.assertFalse(report['passed'])  # historical ceiling still binds
        self.assertEqual(report['cases']['case']['sameRunner']['maxAbsolute'], 0)

    def test_one_ulp_same_runner_regression_fails_inside_historical_budget(self):
        control = deepcopy(self.capture)
        control['cases']['case'][0] = word(1) + 1
        report = self.compare(reference=control)
        case = report['cases']['case']
        self.assertEqual(case['historical']['maxAbsolute'], 0)
        self.assertEqual(case['sameRunner']['maxULP'], 1)
        self.assertFalse(case['passed'])
        self.assertFalse(report['passed'])

    def test_same_runner_signed_zero_must_match_bit_for_bit(self):
        self.profile['words']['gold'][1] = word(0.0)
        self.capture['cases']['case'][1] = word(0.0)
        control = deepcopy(self.capture)
        control['cases']['case'][1] = word(-0.0)
        report = self.compare(reference=control)
        paired = report['cases']['case']['sameRunner']
        self.assertEqual(paired['maxAbsolute'], 0)
        self.assertEqual(paired['maxULP'], 1)
        self.assertEqual(paired['worstIndex'], 1)
        table = self.module.markdown({'comparison': report})
        cells = [[cell.strip() for cell in line.split('|')[1:-1]]
                 for line in table.splitlines()[:3]]
        self.assertEqual(dict(zip(cells[0], cells[2]))['Worst same-runner ULP index'], '1')
        self.assertFalse(report['passed'])

    def test_first_case_fails_its_own_budget_last_case_passes(self):
        self.profile['cases']['case']['tolerance'] = 1e-6
        self.profile['cases']['last'] = {'reference': 'gold', 'tolerance': 1e-4}
        for name in ('case', 'last'):
            self.capture['cases'][name] = [word(1.00005), word(-2)]
        report = self.compare()
        self.assertFalse(report['cases']['case']['passed'])
        self.assertTrue(report['cases']['last']['passed'])
        self.assertFalse(report['passed'])

    def test_control_inventory_and_graph_are_required(self):
        for cases in ({}, dict(self.capture['cases'], extra=[word(1)])):
            with self.assertRaisesRegex(ValueError, 'inventory'):
                self.compare(reference=dict(self.capture, cases=cases))
        for field in ('neighborIndices', 'rowOffsets'):
            with self.subTest(field=field):
                control = deepcopy(self.capture)
                control[field].reverse()
                report = self.compare(reference=control)
                self.assertFalse(report['structureMatches'])
                self.assertFalse(report['passed'])

    def test_alpha_controls_graph_and_layout_accepted_controls_coefficients(self):
        alpha = {'cases': {'knn-legacy': [11], 'progress-builtPCA-2-legacy': [22]}}
        expected = {'knn-explicit': [11], 'progress-builtPCA-2-explicit': [22], 'default-coefficients': [33]}
        accepted = {'cases': {name: [33] for name in expected}}
        control = self.module.alpha_control(alpha, accepted, {'cases': expected})
        self.assertEqual(control['cases'], expected)

    def test_large_controls_compare_both_revisions_to_alpha(self):
        alpha = control_rows()
        case = alpha['pca-sketch']
        compare = self.module.compare_control_cases
        self.assertTrue(compare(alpha, alpha, alpha)['passed'])
        for label in ('candidate', 'accepted'):
            for field in case:
                with self.subTest(label=label, field=field):
                    revisions = {key: deepcopy(alpha) for key in ('candidate', 'accepted')}
                    revisions[label]['pca-sketch'][field][0] += 1
                    report = compare(alpha=alpha, **revisions)
                    self.assertFalse(report['cases']['pca-sketch'][label]['passed'])
                    self.assertFalse(report['passed'])
        # Both new revisions can agree with each other and still disagree with alpha.
        changed = deepcopy(alpha)
        changed['pca-sketch']['coordinates'][1] += 1
        self.assertFalse(compare(changed, changed, alpha)['passed'])
        for label in ('candidate', 'accepted', 'alpha'):
            revisions = {key: dict(alpha) for key in ('candidate', 'accepted', 'alpha')}
            del revisions[label]['pca-sketch']
            with self.assertRaisesRegex(ValueError, 'inventory'):
                compare(**revisions)

    def test_each_revision_requires_complete_control_shapes_even_when_all_agree(self):
        for name in ('pca-sketch', 'pruned-multiblock'):
            for field in ('coordinates', 'distances', 'neighborIndices', 'rowOffsets'):
                for changed in [('alpha',), ('candidate',), ('accepted',), ('alpha', 'candidate', 'accepted')]:
                    with self.subTest(case=name, field=field, revisions=changed):
                        revisions = {label: control_rows() for label in ('candidate', 'accepted', 'alpha')}
                        for label in changed:
                            revisions[label][name][field] = revisions[label][name][field][:2]
                        with self.assertRaisesRegex(ValueError, name + '.*' + field):
                            self.module.compare_control_cases(**revisions)

    def test_direct_pca_checks_each_field_and_each_control(self):
        name = 'exactSmall'
        baseline = {name: pca_rows()[name]}
        with patch.dict(self.module.PCA_SHAPES, {name: (8, 6, 2)}, clear=True):
            for changed in ({'accepted'}, {'candidate'}, {'candidate', 'accepted'}):
                for field in baseline[name]:
                    with self.subTest(changed=changed, field=field):
                        revisions = {key: deepcopy(baseline) for key in ('alpha', 'candidate', 'accepted')}
                        # Distinguish negative zero from positive zero at the original precision.
                        for label in changed:
                            revisions[label][name][field][-1] = 1 << (63 if field.endswith('.mean') else 31)
                        report = self.module.compare_pca_cases(**revisions)
                        self.assertFalse(report['passed'])
                        pairs = report['cases'][name]
                        self.assertEqual({label for label, result in pairs.items() if not result['passed']}, changed)
                        for label in changed:
                            row = pairs[label]['fields'][field]
                            self.assertEqual((row['different'], row['firstDifference']), (1, row['words'] - 1))
            for field in baseline[name]:
                for defect in ('missing', 'short', 'nonfinite', 'wrongType', 'tooWide'):
                    case = deepcopy(baseline)
                    if defect == 'missing':
                        del case[name][field]
                    elif defect == 'short':
                        case[name][field].pop()
                    else:
                        value = (0x7ff0000000000000 if field.endswith('.mean') else 0x7f800000)
                        case[name][field][0] = {'nonfinite': value, 'wrongType': True, 'tooWide': 1 << 64}[defect]
                    with self.subTest(field=field, defect=defect), self.assertRaises(ValueError):
                        self.module.compare_pca_cases(case, case, case)
            for bad in ({}, dict(baseline, extra={})):
                with self.assertRaisesRegex(ValueError, 'inventory'):
                    self.module.compare_pca_cases(bad, bad, bad)

    def test_deviation_table_reports_measured_same_runner_ulp(self):
        control = deepcopy(self.capture)
        control['cases']['case'][0] = word(1) + 3
        report = self.compare(reference=control)
        table = self.module.markdown({'comparison': report})
        header, delimiter, case = [
            [cell.strip() for cell in line.split('|')[1:-1]] for line in table.splitlines()[:3]
        ]
        self.assertEqual(len(delimiter), len(header))
        self.assertEqual(len(case), len(header))
        columns = dict(zip(header, case))
        self.assertEqual(columns['Max ULP vs same-runner control'], '3')
        self.assertEqual((columns['Result'], report['passed']), ('FAIL', False))


if __name__ == '__main__':
    unittest.main()
