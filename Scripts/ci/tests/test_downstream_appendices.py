"""Policy (PR #56 review SW4-1): Appendices A and B of the downstream upgrade list are regenerated from CHANGELOG.md.

WHY: the index of `[Unreleased]` entries (CL keys) was compiled by hand on 2026-10-16 and keyed by position; T18/T19
then added about thirty entries, so the keys pointed at the wrong bullets and 19 Breaking entries had no row. The
generator (Scripts/ci/downstream_appendices.py) derives Appendix A (one row per top-level bullet, title as the stable
anchor, Task and Rows carried over by title or mapped by the task ids in the title) and Appendix B (every Breaking
entry with its rows, unmapped ones listed as `none`) from the CHANGELOG at the current commit, and recomputes the
header's row-count table. Attributable citations follow their indexed entries. Recorded deferrals follow reviewed titles.
The command-line fixtures exercise changed entry positions, Markdown layout, duplicate rows and attribution review.

LIMITS: Task and Rows for an entry whose title changed are carried over only when the first 48 normalized characters
still match; otherwise they come from the task ids in the title, or are `none`. Mapping a new entry by task id
requires a whole-word match in Source. Narrative citations are reviewed against the changelog separately.
"""
from pathlib import Path
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / 'Scripts/ci/downstream_appendices.py'
sys.path.insert(0, str(SCRIPT.parent))


def load():
    spec = importlib.util.spec_from_file_location('downstream_appendices', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHANGELOG = """# Changelog
## [Unreleased]

### Added

- **`Widget` (S01).** Body.

### Changed

- **Breaking: the long title spans
  two lines (R01, R05).** Body line one.
  Body line two.

- **Breaking: no task here.** Body.

- Plain bullet without a bold title (E02).

## [0.3.3] - 2026-09-06

- **Released entry (X99).** Not unreleased.
"""

GUIDE = """# Guide

| Section | Rows |
|---|---|
| 1. Compile-breaking | 0 |
| 3. Behaviour changes | 0 |

## 1. Compile-breaking: removed or renamed public API

| ID | Change | Consumer action | Symbols | Source | Tag |
|---|---|---|---|---|---|
| CB-01 | Removed thing (CL-01). | Do. | `Widget` | S01 (abc1234); CL-01 / CL-03 | stated |

## 3. Behaviour changes with no compile error (the dangerous list)

| ID | Change | Consumer action | Source | Tag |
|---|---|---|---|---|
| BH-01 | Behaviour. | Do. | R05 (def5678); CL-02 | stated |
| BH-02 | Other. | Do. | E02 (0123456) | observed |

## Appendix A. CHANGELOG `[Unreleased]` entry index (CL keys)

old intro

| Key | Section | Entry (title as written) | Task (commit) | Rows |
|---|---|---|---|---|
| CL-01 | Added | `Widget` (S01). | S01 | CB-01 |
| CL-03 | Changed | Breaking: no task here | T07 (fedcba9) | BH-02, CB-01 |

## Appendix B. CHANGELOG Breaking lines mapped to rows

old

## Appendix C. Completeness

kept as is
"""


class ParserTests(unittest.TestCase):
    def test_bullets_titles_and_tasks(self):
        m = load()
        bullets = m.migration_bullets(CHANGELOG)
        self.assertEqual([(b.section, b.title) for b in bullets], [
            ('Added', '`Widget` (S01).'),
            ('Changed', 'Breaking: the long title spans two lines (R01, R05).'),
            ('Changed', 'Breaking: no task here.'),
            ('Changed', 'Plain bullet without a bold title (E02).'),
        ])
        self.assertEqual([m.task_ids(b.title) for b in bullets], [['S01'], ['R01', 'R05'], [], ['E02']])
        self.assertEqual([b.breaking for b in bullets], [False, True, True, False])

    def test_only_the_exact_release_supersedes_the_draft(self):
        m = load()
        draft = '## [Unreleased]\n### Added\n- Draft\n'
        other = ('## [0.4.0-alpha.1]\n- Preview\n## [0.4.01]\n- Wrong patch\n'
                 '## [0.5.0] - 2027-01-01\n- Later\n## [0.4.0] notes\n- Notes\n')
        self.assertEqual([b.title for b in m.migration_bullets(draft + other)], ['Draft'])
        for heading in ('## [0.4.0]', '  ## [0.4.0] - 2026-12-21 ###'):
            with self.subTest(heading=heading):
                text = draft + other + heading + '\n- Released\n## Other\n- Unrelated\n'
                self.assertEqual([b.title for b in m.migration_bullets(text)], ['Released'])
        with self.assertRaisesRegex(ValueError, '0.4.0'):
            m.migration_bullets(other)
        with self.assertRaisesRegex(ValueError, '0.4.0'):
            m.migration_bullets(draft + '## [0.4.0]\n## [0.4.0] - 2026-12-21\n')


class RenderTests(unittest.TestCase):
    def test_inserted_bullet_renumbers_multiple_source_keys_and_limitations(self):
        m = load()
        guide = GUIDE + """
## Appendix E. Limitations

| ID | Limitation | Meaning | Source | Tag |
|---|---|---|---|---|
| LM-01 | Earlier limit. | See the record. | **2026-12-08 amendment.** L04; see CL-05 for the measurements. | stated |
"""
        changelog = CHANGELOG.replace('## [0.3.3]', '- **Measurements (L04).** Body.\n\n## [0.3.3]')
        current = m.regenerate(guide, changelog)
        inserted = changelog.replace('### Added', '### Added\n\n- **New entry.** Body.')
        text = m.regenerate(current, inserted)
        self.assertIn('| CB-01 | Removed thing (CL-01). | Do. | `Widget` | S01 (abc1234); CL-02 / CL-04 | stated |', text)
        self.assertIn('| CL-06 | Changed | Measurements (L04). | L04 | LM-01 |', text)
        self.assertIn('| **2026-12-08 amendment.** L04; see CL-06 for the measurements. | stated |', text)
        self.assertIn('| BH-02 | Other. | Do. | E02 (0123456) | observed |', text)
        self.assertEqual(m.regenerate(text, inserted), text)

    def test_carry_over_mapping_and_unmapped_breaking(self):
        m = load()
        text = m.regenerate(GUIDE, CHANGELOG)
        a = text[text.index('## Appendix A.'):text.index('## Appendix B.')]
        b = text[text.index('## Appendix B.'):text.index('## Appendix C.')]
        self.assertIn('| CL-01 | Added | `Widget` (S01). | S01 | CB-01 |', a)
        self.assertIn('| CL-02 | Changed | Breaking: the long title spans two lines (R01, R05). | R01, R05 | BH-01 |', a)
        self.assertIn('| CL-03 | Changed | Breaking: no task here. | T07 (fedcba9) | BH-02, CB-01 |', a)  # carried over
        self.assertIn('| CL-04 | Changed | Plain bullet without a bold title (E02). | E02 | BH-02 |', a)
        self.assertIn('(2 entries', b)
        self.assertIn('| CL-02 | Breaking: the long title spans two lines (R01, R05). | BH-01 |', b)
        self.assertIn('| CL-03 | Breaking: no task here. | BH-02, CB-01 |', b)
        self.assertIn('| 1. Compile-breaking | 1 |', text)
        self.assertIn('| 3. Behaviour changes | 2 |', text)
        self.assertIn('kept as is', text)
        self.assertEqual(m.regenerate(text, CHANGELOG), text, 'regeneration is idempotent')

    def test_unmapped_breaking_entry_is_listed_as_none(self):
        m = load()
        guide = GUIDE.replace('| CL-03 | Changed | Breaking: no task here | T07 (fedcba9) | BH-02, CB-01 |\n', '')
        guide = guide.replace(' / CL-03', '')
        text = m.regenerate(guide, CHANGELOG)
        b = text[text.index('## Appendix B.'):text.index('## Appendix C.')]
        self.assertIn('| CL-03 | Breaking: no task here. | none |', b)
        self.assertIn('1 entry has no row', b)


def row_line(guide, row_id):
    return next(line for line in guide.splitlines() if line.startswith(f'| {row_id} |'))


class CommittedGuideTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.script = root / SCRIPT.relative_to(ROOT)
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.script)
        shutil.copyfile(SCRIPT.with_name('workload_cancellation.py'), self.script.with_name('workload_cancellation.py'))
        guide = load().GUIDE
        self.guide = root / guide.relative_to(ROOT)
        self.guide.parent.mkdir(parents=True)
        shutil.copyfile(guide, self.guide)
        self.state = self.guide.with_name('state.json')
        shutil.copyfile(guide.with_name('state.json'), self.state)
        self.changelog = root / 'CHANGELOG.md'
        shutil.copyfile(ROOT / 'CHANGELOG.md', self.changelog)

    def command(self, option, expected=0):
        result = subprocess.run([sys.executable, str(self.script), option], capture_output=True, text=True, timeout=120)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, expected, output)
        return output

    def check_idempotence(self):
        current = self.guide.read_bytes()
        self.command('--check')
        self.command('--write')
        self.assertEqual(self.guide.read_bytes(), current)

    def test_accepted_task_corrections_are_local_to_the_statement(self):
        current = self.guide.read_text()
        note = next(line for line in current.splitlines() if line.startswith('**2026-12-08 note.** The sentence above'))
        for original, replacement, status in (
            ('L04 closed as measure-and-document.', '', 'undecided'),
            ('L04 closed as measure-and-document.', 'L03 closed as measure-and-document.', 'undecided'),
            ('[L04 closure](closures/L04.json), status `accepted`', '[L04 closure](closures/L04.json)', 'planned'),
            (note, '', 'planned'),
            (note, note.replace('2026-12-08 ', ''), 'planned'),
            (note, note.replace('L04 is accepted', 'L03 is accepted'), 'planned'),
            ('\n\n' + note, '\n' + note, 'planned'),
            ('No API decision is pending under L04.', 'An API decision is pending under L04.', 'pending'),
        ):
            with self.subTest(correction=replacement):
                self.assertEqual(current.count(original), 1)
                self.guide.write_text(current.replace(original, replacement))
                output = self.command('--check', 1)
                self.assertIn(f'accepted task L04 described as {status}', output)
        self.guide.write_text(current)
        self.command('--check')

    def test_a_source_cell_cannot_resolve_the_limitation_in_a_pipe_optional_table(self):
        current = self.guide.read_text()
        header = '| ID | Limitation | What it means for the upgrade | Source | Tag |'
        padded = current.replace(header, header[1:])
        self.guide.write_text(padded)
        self.command('--check')
        self.guide.write_text(padded.replace('L04 closed as measure-and-document.', ''))
        self.assertIn('LM-09: accepted task L04 described as undecided', self.command('--check', 1))

    def test_appendix_d_resolution_accepts_a_soft_wrap_within_its_paragraph(self):
        current = self.guide.read_text()
        words = 'L04 is accepted as measure-and-document'
        self.assertEqual(current.count(words), 1)
        for wrapped, expected in ((words.replace('accepted as', 'accepted\nas'), 0),
                                  (words.replace('is accepted', 'is\n\naccepted'), 1)):
            with self.subTest(wrapped=wrapped):
                self.guide.write_text(current.replace(words, wrapped))
                output = self.command('--check', expected)
                if expected:
                    self.assertIn('accepted task L04 described as planned', output)

    def test_lm09_decision_may_cite_its_closure_or_integration_revision(self):
        current = self.guide.read_text()
        decision = 'L04 closed as measure-and-document'
        old = decision + '.'
        self.assertEqual(current.count(old), 1)
        for statement, expected in (
            (decision + ' in [the closure](closures/L04.json).', 0),
            (decision + ' at `08a3be7`.', 0),
            (decision + ' in [the closure](closures/L03.json).', 1),
            (decision + ' at `08a3be8`.', 1),
            ('See [the closure](closures/L04.json).', 1),
            ('Check whether ' + decision + ' at `08a3be7`.', 1),
            (decision + ' in [the closure](closures/L04.json)?', 1),
            (decision + ' at `08a3be7` if the review passes.', 1),
        ):
            with self.subTest(statement=statement):
                self.guide.write_text(current.replace(old, statement))
                output = self.command('--check', expected)
                if expected:
                    self.assertIn('LM-09: accepted task L04 described as undecided', output)
        self.guide.write_text(current)
        self.command('--check')

    def test_l04_references_resolve_to_the_recorded_identity_in_both_decisions(self):
        current = self.guide.read_text()
        recorded = '08a3be769f89c1075f469126c9683c4d51174c4b'
        other = '40045e7edd8cd535512c409b42591d9d86f3f39a'
        closure = 'closures/L04.json'
        original_note = '([closure](closures/L04.json), integration revision `08a3be7`)'
        decision = 'L04 closed as measure-and-document'
        for sha, path, expected in (
                (recorded[:7], closure, 0), (recorded[:7].upper(), closure, 0), (recorded, closure, 0),
                (recorded.upper(), closure, 0), (other[:7], closure, 1), (other[:7].upper(), closure, 1),
                (other, closure, 1), (other.upper(), closure, 1),
                (recorded[:-1] + '0', closure, 1), (recorded[:7], './' + closure, 0),
                (recorded[:7], 'closures/L03.json', 1)):
            suffix = f'at `{sha}`' if path == closure else f'in [the closure]({path})'
            for old, new, status in (
                    (decision + '.', f'{decision} {suffix}.', 'undecided'),
                    (original_note, f'([closure]({path}), integration revision `{sha}`)', 'planned')):
                with self.subTest(sha=sha, path=path, status=status):
                    self.assertEqual(current.count(old), 1)
                    self.guide.write_text(current.replace(old, new))
                    output = self.command('--check', expected)
                    if expected:
                        self.assertIn(f'accepted task L04 described as {status}', output)
        self.guide.write_text(current)
        self.command('--check')

    def test_status_rule_uses_the_state_for_each_task(self):
        current = self.guide.read_text()
        for status in ('planned', 'undecided', 'pending', 'open'):
            with self.subTest(status=status):
                self.guide.write_text(current + f'\nL03 remains {status}.\n')
                self.assertIn(f'accepted task L03 described as {status}', self.command('--check', 1))
        state = json.loads(self.state.read_text())
        next(task for task in state['tasks'] if task['id'] == 'L03')['status'] = 'planned'
        self.state.write_text(json.dumps(state))
        self.command('--check')

    def test_historical_lm09_open_task_requires_a_dated_resolution(self):
        # The M39 sentence and the complete row as published at c4ba49f.
        stale = 'The manifold and PCA memory/work envelope (L04) remains open.'
        historical_row = (
            '| LM-09 | ' + stale + ' PCA, UMAP and the other manifold algorithms run synchronously in memory without '
            'a selected corpus or sample budget. BH-68 supersedes the UMAP cancellation limitation. Cancellation for PCA '
            'and the other manifold algorithms remains unspecified. | Size PCA/UMAP inputs using client measurements. '
            'For UMAP cancellation checkpoints, see BH-68. | BH-68, `Docs/Linear_Algebra_and_Projection.md`, '
            '`UMAPCancellationTests` | stated |')
        current = self.guide.read_text()
        for document in (current.replace(row_line(current, 'LM-09'), historical_row), current + '\n' + stale + '\n'):
            self.guide.write_text(document)
            self.assertIn('accepted task L04 described as open', self.command('--check', 1))
        self.guide.write_text(current + '\n' + stale + '\n\n**2026-12-11 correction.** L04 is accepted.\n')
        self.command('--check')

    def test_possessive_status_and_affirmative_dated_corrections(self):
        current = self.guide.read_text()
        for stale in ('L03’s status is pending.', "L03's status is pending.", 'L03 remains pending.'):
            for note, expected in (
                ('', 1),
                ('Check whether L03 is accepted before proceeding.', 1),
                ('L03 is accepted?', 1),
                ('L04 is accepted.', 1),
                ('L03 is accepted.', 0),
            ):
                with self.subTest(stale=stale, note=note):
                    suffix = '\n\n**2026-12-11 note.** ' + note if note else ''
                    self.guide.write_text(current + '\n' + stale + suffix + '\n')
                    result = self.command('--check', expected)
                    if expected:
                        self.assertIn('accepted task L03 described as pending', result)

    def test_lm09_rejects_a_new_cancellation_denial_in_the_amended_cell(self):
        current = self.guide.read_text()
        row = row_line(current, 'LM-09')
        cells = row.split('|')
        cells[2] += '<br><br>**2026-12-11 correction.** `Operations.umap` cannot be cancelled. '
        self.guide.write_text(current.replace(row, '|'.join(cells)))
        self.assertIn('LM-09', self.command('--check', 1))
        self.guide.write_text(current)
        self.check_idempotence()

    def test_lm09_graph_evidence_covers_the_standalone_call_only(self):
        current = self.guide.read_text()
        row = row_line(current, 'LM-09')
        standalone = ('Standalone `KNNGraph.bruteForce` cannot be cancelled by starting in an already-cancelled task '
                      'on the tested Euclidean and cosine graphs')
        references = (' (`UMAPCancellationTests.standaloneGraphBuilderRetainsCancelledTaskBehavior` and '
                      '`UMAPMetricTests.standaloneCosineRunsInCancelledTask`).')
        nested = standalone.removeprefix('Standalone ').replace('by starting in', 'when called from `Operations.umap` in')
        for claim, expected in ((standalone, 0), (nested, 1), (standalone + ', and neither can `Operations.umap`', 1)):
            with self.subTest(claim=claim):
                cells = row.split('|')
                cells[3] += ' ' + claim + references + ' '
                self.guide.write_text(current.replace(row, '|'.join(cells)))
                output = self.command('--check', expected)
                if expected:
                    self.assertIn('LM-09: unsupported cancellation claim', output)

    def test_check_rejects_unmapped_added_changed_and_api_entries(self):
        for section in ('Added', 'Changed', 'API'):
            with self.subTest(section=section):
                # O03's historical exemption applies only to its named internal storage change.
                title = 'Independent consumer entry (O03).'
                self.guide.write_text(GUIDE)
                self.changelog.write_text(CHANGELOG.replace('## [0.3.3]',
                    f'### {section}\n\n- **{title}** Body.\n\n## [0.3.3]'))
                self.command('--write')
                output = self.command('--check', expected=1)
                self.assertIn(title, output)
                self.assertIn(section, output)

    def test_unmapped_title_with_a_pipe_is_reported_after_write(self):
        guide = self.guide.read_text()
        changelog = load().migration_section(self.changelog.read_text())
        for expression in ('read | write', r'read \| write'):
            with self.subTest(expression=expression):
                title = f'An option using the expression `{expression}`.'
                self.guide.write_text(guide)
                self.changelog.write_text(changelog + f'\n### Added\n\n- **{title}** Example.\n')
                self.command('--write')
                self.assertIn(title, self.command('--check', expected=1))

    def test_required_headings_accept_optional_atx_closing_hashes(self):
        guide = self.guide.read_text()
        changelog = load().migration_section(self.changelog.read_text())
        title = 'A new consumer option.'
        for section, heading in [('Added', '### Added ###'), ('Changed', '  ### Changed  ##'),
                                 ('API', '###\tAPI\t# \t')]:
            with self.subTest(heading=heading):
                self.guide.write_text(guide)
                self.changelog.write_text(changelog + f'\n{heading}\n\n- **{title}** Example.\n')
                self.command('--write')
                self.assertIn(f'({section}): {title}', self.command('--check', expected=1))

    def test_mapped_pipe_title_round_trips_in_both_appendices(self):
        for expression, escaped in [('read | write', r'read \| write'), (r'read \| write', r'read \\| write')]:
            with self.subTest(expression=expression):
                title = f'Breaking changes for `{expression}`.'
                cell = f'Breaking changes for `{escaped}`.'
                self.guide.write_text(GUIDE)
                self.changelog.write_text(CHANGELOG.replace('## [0.3.3]',
                    f'### API\n\n- **{title}** Example.\n\n## [0.3.3]'))
                self.command('--write')
                guide = self.guide.read_text()
                seed = f'| CL-05 | API | {cell} | none | none |'
                self.assertIn(seed, guide)
                row = '| BH-03 | New option. | Choose a mode. | Mode selection | stated |'
                mapped = f'| CL-05 | API | {cell} | Mode selection | BH-03 |'
                last = row_line(guide, 'BH-02')
                self.guide.write_text(guide.replace(last, last + '\n' + row).replace(seed, mapped))
                self.command('--write')
                guide = self.guide.read_text()
                self.assertIn(mapped, guide)
                self.assertIn(f'| CL-05 | {cell} | BH-03 |', guide)
                self.check_idempotence()

    def test_write_preserves_a_mapping_from_a_legacy_unescaped_title(self):
        title = 'Breaking changes for `read | write`.'
        self.guide.write_text(GUIDE.replace('Breaking: no task here', title))
        self.changelog.write_text(CHANGELOG.replace('Breaking: no task here.', title))
        self.command('--write')
        cell = r'Breaking changes for `read \| write`.'
        self.assertIn(f'| CL-03 | Changed | {cell} | T07 (fedcba9) | BH-02, CB-01 |', self.guide.read_text())
        self.check_idempotence()

    def test_removed_placement_body_row_is_reported_after_write(self):
        guide = self.guide.read_text()
        self.guide.write_text(guide.replace(row_line(guide, 'NA-18') + '\n', '', 1))
        self.command('--write')
        output = self.command('--check', expected=1)
        self.assertIn('UMAP starting positions (item 3.5).', output)
        self.assertIn('NA-18', output)

    def test_required_entries_report_a_missing_id_alongside_a_real_row(self):
        guide = self.guide.read_text()
        changelog = load().migration_section(self.changelog.read_text())
        entry = next(line for line in guide.splitlines() if ' | UMAP starting positions (item 3.5). | ' in line)
        for section in ('Added', 'Changed', 'API'):
            with self.subTest(section=section):
                self.guide.write_text(guide.replace(entry, entry.replace(' | NA-18 |', ' | NA-18, NA-999 |')))
                self.changelog.write_text(changelog.replace('### Added', f'### {section}', 1))
                self.command('--write')
                output = self.command('--check', expected=1)
                self.assertIn(f'({section}): UMAP starting positions (item 3.5).', output)
                self.assertIn('NA-999', output)

    def test_placement_row_and_named_o03_exception_pass(self):
        guide = self.guide.read_text()
        self.assertIn('`Operations.umapPlacementStart`', row_line(guide, 'NA-18'))
        self.assertRegex(guide, r'\| Added \| UMAP starting positions \(item 3\.5\)\. \| [^|\n]+ \| NA-18 \|')
        self.assertIn('| Changed | Redundant storage detaches and unused result-array initializations are removed '
                      '(O03). | O03 | none |', guide)
        self.check_idempotence()

    def test_new_item_number_maps_to_its_source_row(self):
        self.guide.write_text(GUIDE.replace('E02 (0123456)', 'E02 (0123456), item 3.5'))
        self.changelog.write_text(CHANGELOG)
        self.command('--write')
        self.changelog.write_text(CHANGELOG.replace('### Added\n',
            '### Added\n\n- **UMAP starting positions (item 3.5).** Body.\n'))
        self.command('--write')
        self.assertIn('| CL-01 | Added | UMAP starting positions (item 3.5). | item 3.5 | BH-02 |', self.guide.read_text())
        self.check_idempotence()

    def test_auto_mapping_requires_the_complete_dotted_item(self):
        for source, entry, expected in [('3.6.1', '3.6', False), ('3.6', '3.6.1', False),
                                        ('3.6.1', '3.6.2', False), ('3.6.1', '3.6.1', True)]:
            with self.subTest(source=source, entry=entry):
                row = f'| BH-03 | New method. | Call it. | item {source}. | stated |'
                last = row_line(GUIDE, 'BH-02')
                self.guide.write_text(GUIDE.replace(last, last + '\n' + row))
                title = f'An additional method (item {entry}).'
                self.changelog.write_text(CHANGELOG.replace('## [0.3.3]', f'### Added\n\n- **{title}**\n\n## [0.3.3]'))
                self.command('--write')
                if expected:
                    self.assertIn(f'| {title} | item {entry} | BH-03 |', self.guide.read_text())
                    self.check_idempotence()
                else:
                    self.assertIn(title, self.command('--check', expected=1))
                    self.assertIn(f'| {title} | item {entry} | none |', self.guide.read_text())

    def test_documentation_only_provider_hooks_needs_a_row_under_api(self):
        text = load().migration_section(self.changelog.read_text())
        start = text.index('- **Provider hooks.**')
        end = text.index('\n\n', start)
        self.changelog.write_text(text[:start] + '### API\n\n' + text[start:end] + '\n\n### Documentation' + text[end:])
        self.command('--write')
        self.assertIn('(API): Provider hooks.', self.command('--check', expected=1))

    def test_issue_and_letter_task_ids_still_map_as_complete_ids(self):
        title = 'Consumer options (X99, #73).'
        extra = ['| BH-03 | Third. | Do. | X99. | stated |',
                 '| BH-04 | Fourth. | Do. | issue #73. | stated |',
                 '| BH-06 | Another change. | Do. | X990, #730. | stated |']
        last = row_line(GUIDE, 'BH-02')
        self.guide.write_text(GUIDE.replace(last, '\n'.join([last, *extra])))
        self.changelog.write_text(CHANGELOG.replace('## [0.3.3]', f'### Added\n\n- **{title}**\n\n## [0.3.3]'))
        self.command('--write')
        self.assertIn(f'| {title} | X99, #73 | BH-03, BH-04 |', self.guide.read_text())
        self.check_idempotence()

    def test_check_rejects_and_write_repairs_a_wrong_source_key(self):
        self.guide.write_text(GUIDE.replace('Behaviour.', 'Behaviour described in detail. ' * 8))
        self.changelog.write_text(CHANGELOG)
        self.command('--write')
        self.command('--check')
        current = self.guide.read_text()
        self.assertIn('R05 (def5678); CL-02', current)
        wrong = current.replace('R05 (def5678); CL-02', 'R05 (def5678); CL-01')
        self.guide.write_text(wrong)
        difference = self.command('--check', expected=1)
        self.assertIn('R05 (def5678); CL-01', difference)
        self.assertIn('R05 (def5678); CL-02', difference)
        self.assertEqual(self.guide.read_text(), wrong)
        self.command('--write')
        self.assertEqual(self.guide.read_text(), current)
        self.check_idempotence()

    def test_source_tables_survive_header_padding_and_optional_delimiter_pipes(self):
        guide = self.guide.read_text()
        for row_id in ('CB-05', 'BH-17', 'LM-09'):
            row = row_line(guide, row_id)
            header = guide[:guide.index(row)].rsplit('\n| ID |', 1)[1].splitlines()[0]
            header = '| ID |' + header
            delimiter = guide.split(header + '\n', 1)[1].splitlines()[0]
            for layout in ('padding', 'delimiter'):
                with self.subTest(row_id=row_id, layout=layout):
                    heading = header + '\n' + delimiter
                    new_heading = (header.replace('Source |', 'Source  |') + '\n' + delimiter
                                   if layout == 'padding' else header + '\n' + delimiter.strip('|'))
                    prefix, source, tag = row.rsplit(' | ', 2)
                    citing_row = ' | '.join((prefix + r' (CL-999 \| note)', source + r' \| record', tag))
                    current = guide.replace(heading, new_heading).replace(row, citing_row)
                    current += '\n| ID | Change | Consumer action | Evidence | Tag |\n|---|---|---|---|---|\n'
                    current += '| ZZ-01 | Related CL-999. | Do. | CL-999 | stated |\n'
                    self.guide.write_text(current)
                    self.command('--check')
                    wrong = citing_row.replace(source, re.sub(r'\bCL-\d+\b', 'CL-999', source, count=1))
                    self.guide.write_text(current.replace(citing_row, wrong))
                    self.assertIn(row_id, self.command('--check', expected=1))
                    self.command('--write')
                    self.assertEqual(self.guide.read_text(), current)
                    self.check_idempotence()

    def test_duplicate_row_within_one_index_entry_counts_once(self):
        current = self.guide.read_text()
        appendix = current.split('## Appendix A.', 1)[1].split('## Appendix B.', 1)[0]
        for row_id in ('BC-01', 'SG-02'):
            with self.subTest(row_id=row_id):
                entry = next(line for line in appendix.splitlines() if line.startswith('| CL-')
                             and row_id in line.rsplit(' | ', 1)[-1])
                prefix, mappings = entry.rsplit(' | ', 1)
                duplicate = prefix + ' | ' + mappings.replace(row_id, f'{row_id}, {row_id}')
                self.guide.write_text(current.replace(entry, duplicate))
                self.command('--check', expected=1)
                self.command('--write')
                self.assertEqual(self.guide.read_text(), current)
                self.check_idempotence()

    def test_tagged_insertion_requires_review_before_replacing_the_old_index(self):
        guide = self.guide.read_text()
        changelog = load().migration_section(self.changelog.read_text())
        self.changelog.write_text(changelog.replace('### Added\n', '### Added\n\n- **Benchmark report filters (V04).**\n', 1))
        for option in ('--check', '--write', '--check'):
            output = self.command(option, expected=1)
            self.assertIn('BC-04', output)
            calibration = next(line for line in output.splitlines() if 'BC-04' in line)
            old_key = re.search(r'CL-(\d+)', row_line(guide, 'BC-04').rsplit(' | ', 2)[1])
            self.assertIn(old_key.group(), calibration)
            self.assertIn(f'CL-{int(old_key[1]) + 1:02d}', calibration)
            self.assertNotIn('BC-01', output)
            self.assertNotIn('LM-06', output)
            self.assertRegex(output, r'(?i)review')
            self.assertEqual(self.guide.read_text(), guide)

    def test_deferred_source_survives_an_insertion_that_equalizes_only_its_counts(self):
        guide = self.guide.read_text()
        row = row_line(guide, 'BC-01')
        prefix, source, tag = row.rsplit(' | ', 2)
        deferred = ' | '.join((prefix, source + '; V99', tag))
        self.guide.write_text(guide.replace(row, deferred))
        self.command('--check')
        changelog = load().migration_section(self.changelog.read_text())
        self.changelog.write_text(changelog.replace('### Added\n', '### Added\n\n- **A separate report task (V99).**\n', 1))
        self.command('--check', expected=1)
        self.command('--write')
        current = self.guide.read_text()
        self.assertIn('| CL-01 | Added | A separate report task (V99). | V99 | BC-01 |', current)
        # Both manual citations move with their own titles, even though two rows now map to BC-01.
        shifted = re.sub(r'CL-(\d+)', lambda m: f'CL-{int(m[1]) + 1:02d}', deferred)
        self.assertEqual(row_line(current, 'BC-01'), shifted)
        self.check_idempotence()

    def test_rollover_preserves_the_guide_and_ignores_conflicting_future_entries(self):
        m = load()
        section = m.migration_section(self.changelog.read_text())
        body = section.split('\n', 1)[1]
        current = self.guide.read_bytes()
        for future in ('', '### Added\n\n- **Benchmark report filters (V04).**\n'):
            with self.subTest(future=future):
                self.changelog.write_text('## [Unreleased]\n\n' + future + '\n## [0.4.0] - 2026-12-21\n' + body)
                self.check_idempotence()
                self.assertEqual(self.guide.read_bytes(), current)

        # A good copy in the next draft must not hide a missing entry in the release.
        self.changelog.write_text('## [Unreleased]\n' + body + '\n## [0.4.0]\n')
        for option in ('--check', '--write'):
            self.assertIn('CB-01', self.command(option, expected=1))
            self.assertEqual(self.guide.read_bytes(), current)

    def test_deferred_sources_reject_drift_before_write(self):
        guide = self.guide.read_text()
        m = load()
        indexed = [key for key, *_ in m.APPENDIX_ROW.findall(guide)]
        self.assertEqual(len(m.DEFERRED_SOURCE_TITLES), 13)
        for row_id in m.DEFERRED_SOURCE_TITLES:
            with self.subTest(row_id=row_id):
                row = row_line(guide, row_id)
                prefix, source, tag = row.rsplit(' | ', 2)
                cited = m.CL_KEY.findall(source)
                other = next(key for key in indexed if key not in cited)
                wrong = guide.replace(row, ' | '.join((prefix, m.CL_KEY.sub(other, source, count=1), tag)))
                self.assertNotEqual(wrong, guide)
                self.guide.write_text(wrong)
                self.assertIn(row_id, self.command('--write', expected=1))
                self.assertEqual(self.guide.read_text(), wrong)

    def assert_deferred_review(self, row_id, guide, changelog):
        self.changelog.write_text(changelog)
        for option in ('--check', '--write'):
            with self.subTest(option=option):
                self.guide.write_text(guide)
                before = self.guide.read_bytes()
                output = self.command(option, expected=1)
                self.assertIn(row_id, output)
                self.assertIn('deferred title', output)
                self.assertEqual(self.guide.read_bytes(), before)

    def test_deferred_titles_require_unique_normalized_matches_and_exact_spelling(self):
        m = load()
        guide = self.guide.read_text()
        text = m.migration_section(self.changelog.read_text())
        bullets = m.migration_bullets(text)
        for row_id in ('NA-02', 'BH-12'):
            title, = m.DEFERRED_SOURCE_TITLES[row_id]
            variant = title.removesuffix('.')
            self.assertNotEqual(title, variant)
            self.assertEqual(m.normalize(title), m.normalize(variant))
            bullet = '- ' + next(b.body for b in bullets if b.title == title)
            entry = next(line for line in guide.splitlines() if line.startswith('| CL-') and f' | {title} | ' in line)
            near = entry.replace(title, variant)
            other = m.CL_KEY.sub('CL-999', near, count=1)
            alias = bullet.replace('.**', '**', 1)
            for case, rows in (('variant alone', near), ('variant first', other + '\n' + entry),
                               ('original first', entry + '\n' + other),
                               ('reused key', entry.replace(title, 'Independent item.') + '\n' + entry)):
                with self.subTest(row=row_id, previous=case):
                    self.assert_deferred_review(row_id, guide.replace(entry, rows), text)
            for case, items in (('variant alone', alias), ('variant first', alias + '\n' + bullet),
                                ('original first', bullet + '\n' + alias)):
                with self.subTest(row=row_id, proposed=case):
                    self.assert_deferred_review(row_id, guide, text.replace(bullet, items))

    def test_deferred_sources_follow_distinct_titles_on_reorder(self):
        m = load()
        text = m.migration_section(self.changelog.read_text())
        guide = self.guide.read_bytes()
        title, = m.DEFERRED_SOURCE_TITLES['NA-02']
        entry = '- ' + next(b.body for b in m.migration_bullets(text) if b.title == title)
        heading, body = text.split('\n', 1)
        reordered = heading + '\n\n### Added\n\n' + entry + '\n' + body.replace(entry, '', 1)
        self.changelog.write_text(reordered)
        self.command('--write')
        source = row_line(self.guide.read_text(), 'NA-02').rsplit(' | ', 2)[1]
        self.assertEqual(m.CL_KEY.findall(source), ['CL-01'])
        self.check_idempotence()
        self.changelog.write_text(text)
        self.command('--write')
        self.assertEqual(self.guide.read_bytes(), guide)
        self.check_idempotence()

    def test_deferred_titles_cannot_disappear_or_become_ambiguous(self):
        text = load().migration_section(self.changelog.read_text())
        title = '`ComputeDevice.isSupportedByCore` and `ComputeDevice.coreSupportedDevices`.'
        current = self.guide.read_text()
        for replacement in (title + ' Revised.', title + '**\n- **' + title):
            with self.subTest(replacement=replacement):
                self.assert_deferred_review('NA-02', current, text.replace(title, replacement))

    def test_added_wrong_key_requires_review_even_after_write(self):
        guide = self.guide.read_text()
        for row_id in ('SG-02', 'BC-01'):
            with self.subTest(row_id=row_id):
                row = row_line(guide, row_id)
                prefix, source, tag = row.rsplit(' | ', 2)
                wrong = guide.replace(row, ' | '.join((prefix, source + '; CL-01', tag)))
                self.guide.write_text(wrong)
                for option in ('--check', '--write', '--check'):
                    output = self.command(option, expected=1)
                    self.assertIn(row_id, output)
                    self.assertIn('CL-01', output)
                    self.assertEqual(self.guide.read_text(), wrong)

    def test_unequal_source_and_index_counts_preserve_attribution(self):
        guide = GUIDE.replace('E02 (0123456)', 'E02 (0123456); CL-77')
        guide = guide.replace('R05 (def5678); CL-02', 'R05 (def5678); CL-77 and CL-78')
        guide += """
## Appendix E. Limitations

| ID | Limitation | Meaning | Source | Tag |
|---|---|---|---|---|
| LM-01 | Limit. | See the record. | Closure only; CL-77 | stated |
"""
        self.guide.write_text(guide)
        self.changelog.write_text(CHANGELOG)
        for option in ('--check', '--write'):
            output = self.command(option, expected=1)
            for row_id in ('BH-01', 'BH-02', 'LM-01'):
                self.assertIn(row_id, output)
            self.assertEqual(self.guide.read_text(), guide)

    def test_replacing_a_cited_entry_with_another_for_the_same_task_requires_review(self):
        self.guide.write_text(GUIDE)
        self.changelog.write_text(CHANGELOG)
        self.command('--write')
        current = self.guide.read_text()
        self.changelog.write_text(CHANGELOG.replace('`Widget` (S01).', 'Another change (S01).'))
        for option in ('--write', '--check'):
            self.assertIn('CB-01', self.command(option, expected=1))
            self.assertEqual(self.guide.read_text(), current)

    def test_insertion_and_effective_reorder_follow_entries(self):
        self.guide.write_text(GUIDE)
        self.changelog.write_text(CHANGELOG)
        self.command('--write')
        current = self.guide.read_text()
        inserted = CHANGELOG.replace('### Added\n', '### Documentation\n\n- **Independent entry.**\n\n### Added\n', 1)
        self.changelog.write_text(inserted)
        self.command('--check', expected=1)
        self.command('--write')
        after = self.guide.read_text()
        self.assertIn('CL-02 / CL-04', row_line(after, 'CB-01'))
        self.assertIn('R05 (def5678); CL-03', row_line(after, 'BH-01'))
        self.assertEqual(row_line(after, 'BH-02'), row_line(current, 'BH-02'))
        self.check_idempotence()
        first = inserted.index('- **Breaking: the long')
        second = inserted.index('- **Breaking: no task')
        end = inserted.index('- Plain bullet')
        reordered = inserted[:first] + inserted[second:end] + inserted[first:second] + inserted[end:]
        self.changelog.write_text(reordered)
        self.command('--check', expected=1)
        self.command('--write')
        reordered_guide = self.guide.read_text()
        self.assertIn('CL-02 / CL-03', row_line(reordered_guide, 'CB-01'))
        self.assertIn('R05 (def5678); CL-04', row_line(reordered_guide, 'BH-01'))
        self.assertEqual(row_line(reordered_guide, 'BH-02'), row_line(after, 'BH-02'))
        self.check_idempotence()

    def test_committed_guide_matches_the_changelog(self):
        result = subprocess.run([sys.executable, str(SCRIPT), '--check'], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-2000:])


if __name__ == '__main__':
    unittest.main()
