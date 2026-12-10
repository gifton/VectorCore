"""Check the current release declaration against the qualified compiled-input manifest."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
from qualification_records import sha

ROOT = CI.parents[1]
LIST_MARKER = r' {0,3}(?:[-*+]|\d+[.)])[ \t]+'
HEADING = r' {0,3}#{1,6}(?:[ \t]+|$)'
FENCE = r' {0,3}(`{3,}|~{3,})'
RULE = r' {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$'


def prose(source):
    """Keep Markdown prose and headings, excluding fenced, quoted and indented examples."""
    lines = []
    fence = None
    quoted = False
    for line in source.splitlines():
        if fence:
            if re.fullmatch(r' {0,3}' + fence[0] + '{' + str(len(fence)) + r',}[ \t]*', line):
                fence = None
            continue
        quote = re.match(r'(?: {0,3}>[ \t]?)+(.*)', line)
        if quote:
            content = quote[1]
            underline = quoted and re.fullmatch(r' {0,3}(?:=+|-+)[ \t]*', content)
            quoted = bool(content.strip() and not underline
                          and not re.match(HEADING + '|' + RULE + '|' + FENCE + r'| {4}|\t', content))
            lines.append('')
            continue
        opening = re.match(FENCE, line)
        if quoted and line.strip() and not (opening or re.match(HEADING + '|' + RULE + '|' + LIST_MARKER, line)):
            continue  # A lazy continuation is still part of the quoted paragraph.
        quoted = False
        if opening:
            fence = opening[1]
            lines.append('')
        elif re.match(r' {4}|\t', line):
            lines.append('')
        else:
            lines.append(line)
    return '\n'.join(lines)


RELEASE_SUBJECT = r'(?:stable (?:[\d.]+ )?)?release(?: (?:work|preparation))?(?: and candidate qualification)?'
TREE_SUBJECT = r'(?:the )?current (?:development )?(?:tree|branch)'
RELEASE = re.compile(RELEASE_SUBJECT + r'\s+(?:is|are|remains?|has|have|resumes?|continues?|will)\b', re.I)
PAUSE = re.compile(RELEASE_SUBJECT + r'\s+(?:is|are|remains?) paused\b', re.I)
TREE = re.compile(TREE_SUBJECT + r'\b', re.I)
UNQUALIFIED = re.compile(r'\s+(?:is|remains?)\s+(?:(?:now|currently|explicitly)\s+)?'
                         r'(?:unqualified|not the qualified candidate)\b', re.I)
DATE = r'\d{4}-\d{2}-\d{2}'
CORRECTION = re.compile(r'^\*\*(?=[^*]*\b(?:correction|decision|update)\b)[^*]*?(' + DATE + r')[^*]*\*\*\s*', re.I)
HISTORICAL = re.compile(r'\b(?:archive[d]?|historical|example|previous)\b', re.I)


def decision_paragraphs(body):
    """Yield each paragraph with the line numbers of its enclosing list items."""
    items = []
    words = []
    for line_number, line in enumerate(body.splitlines()):
        marker = re.match(LIST_MARKER, line)
        if words and (marker or not line.strip()):
            yield tuple(number for number, _ in items), ' '.join(words)
            words = []
        if not line.strip():
            continue
        if not words:
            indent = len(line) - len(line.lstrip())
            while items and indent < items[-1][1]:
                items.pop()
        if marker:
            items.append((line_number, marker.end()))
            line = line[marker.end():]
        words.extend(line.split())
    if words:
        yield tuple(number for number, _ in items), ' '.join(words)


def current_is_paused_or_unqualified(status):
    section = re.search(r'^## (Current [^\n]+)\n(.*?)(?=^#{1,3} |\Z)', status, re.M | re.S)
    if not section:
        return False
    heading = re.search(DATE, section[1])
    heading_date = heading[0] if heading else ''
    fields = {}
    decisions = [(heading_date, fields)]
    historical_item = None
    for items, text in decision_paragraphs(section[2]):
        if historical_item in items:
            continue
        correction = CORRECTION.match(text)
        if HISTORICAL.match(text.lstrip('*')) or (correction and HISTORICAL.search(correction[0])):
            historical_item = items[-1] if items else None
            if correction and not items:
                fields = {}  # Subsequent paragraphs belong to this archived decision.
            continue
        if correction:
            fields = {}
            decisions.append((correction[1], fields))
            text = text[correction.end():]
        for sentence in re.split(r'(?<=[.!?])\s+', text.replace('**', '')):
            if RELEASE.match(sentence):
                fields['paused'] = bool(PAUSE.match(sentence))
            tree = TREE.match(sentence)
            if tree:
                fields['unqualified'] = bool(UNQUALIFIED.match(sentence, tree.end()))

    effective = {}
    latest = heading_date
    for date, fields in decisions:
        if fields and date >= latest:
            latest, effective = date, fields
    # An explicit qualification claim about this tree is checked against the changed manifest.
    return effective.get('unqualified', effective.get('paused', False))


def check_status(root):
    status = prose((root / 'RELEASE_STATUS.md').read_text())
    qualified = re.search(r'\*\*Required local qualification is complete\*\* for the [^`]*candidate\s+'
                          r'`([a-f0-9]{40})`\.\s*\[Recorded results\]\(([^)]+)\)', status)
    if not qualified:
        raise ValueError('missing qualified candidate revision and results link')
    page = root / qualified[2]
    link = re.search(r'\[Portable scope and digest records\]\(([^)]+\.json)\)', prose(page.read_text()), re.I)
    if not link:
        raise ValueError('qualification page is missing its portable digest record link')
    record = json.loads((page.parent / link[1]).read_text())
    if record['sourceCommit'] != qualified[1]:
        raise ValueError('qualified candidate revision differs from its recorded results')
    if not re.fullmatch('[0-9a-f]{64}', record['sourceManifestSHA256']):
        raise ValueError('qualified candidate has an invalid manifest digest')

    # Same input inventory and sorted JSON representation as the qualification record.
    files = [root / 'Package.swift']
    for name in ('Sources', 'Tests', 'Benchmarks'):
        directory = root / name
        if not directory.is_dir():
            raise ValueError('missing compiled input directory: ' + name)
        files.extend(path for path in directory.rglob('*') if path.is_file())
    manifest = {path.relative_to(root).as_posix(): sha(path) for path in files}
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    if hashlib.sha256(encoded).hexdigest() == record['sourceManifestSHA256']:
        return

    if not current_is_paused_or_unqualified(status):
        raise ValueError('compiled inputs differ from the qualified candidate. Declare current release work paused or the tree unqualified.')


class ReleaseStatusTests(unittest.TestCase):
    def test_current_tree_has_accurate_release_status(self):
        check_status(ROOT)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ('Sources', 'Tests', 'Benchmarks', 'Docs'):
            (self.root / name).mkdir()
        self.package = self.root / 'Package.swift'
        self.package.write_text('qualified package')
        self.revision = 'a' * 40
        manifest = json.dumps({'Package.swift': sha(self.package)}, sort_keys=True, indent=2) + '\n'
        record = {'sourceCommit': self.revision, 'sourceManifestSHA256': hashlib.sha256(manifest.encode()).hexdigest()}
        (self.root / 'Docs/results.json').write_text(json.dumps(record))
        self.page = self.root / 'Docs/results.md'
        self.page.write_text('[Portable scope and digest records](results.json)\n')
        self.qualified = ('## Platform coverage\n\n**Required local qualification is complete** for the candidate\n'
                          f'`{self.revision}`. [Recorded results](Docs/results.md)\n')
        self.status = self.root / 'RELEASE_STATUS.md'
        self.status.write_text(self.qualified)

    def declare(self, decision, heading='Current consumer development'):
        self.package.write_text('changed package')
        self.status.write_text('## ' + heading + '\n\n' + decision + '\n\n' + self.qualified)

    def test_candidate_and_changed_tree_controls(self):
        check_status(self.root)
        self.package.write_text('changed package')
        with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
            check_status(self.root)
        for decision in ('Stable release preparation and candidate qualification are **paused**.',
                         'The current tree is not the qualified candidate.', '- Release work is paused.',
                         'Release work is active. The current tree is unqualified.'):
            with self.subTest(decision=decision):
                self.declare(decision)
                check_status(self.root)
        self.declare('Release work is active.')
        with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
            check_status(self.root)
        self.status.write_text(self.qualified.replace(self.revision, 'b' * 40))
        with self.assertRaisesRegex(ValueError, 'candidate revision'):
            check_status(self.root)

    def test_active_declaration_excludes_archived_examples(self):
        pause = 'Release work is paused.'
        for example in ('```text\n\n' + pause + '\n\n```', '~~~~\n\n' + pause + '\n\n~~~~',
                        '> Historical note. ' + pause, '### Archived decision\n\n' + pause):
            with self.subTest(example=example):
                self.declare('Release work is active. The current tree is the qualified candidate.\n\n' + example)
                with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                    check_status(self.root)

    def test_latest_current_decision_takes_effect(self):
        pause = 'Stable release preparation and candidate qualification are paused.'
        resume = '**2026-12-10 correction.** Release work has resumed. The current tree is the qualified candidate.'
        self.declare(pause + '\n\n' + resume)
        with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
            check_status(self.root)
        self.declare(resume + '\n\n**2026-12-11 correction.** The current branch is unqualified.')
        check_status(self.root)
        self.declare(pause + '\n\n' + resume + '\n\n**Correction, 2026-12-09.** Release work is paused.')
        with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
            check_status(self.root)

    def test_effective_date_includes_the_heading_and_every_sentence_of_a_correction(self):
        active = 'Release work has resumed. The current tree is the qualified candidate.'
        pause = 'Release work is paused.'
        for decision in (pause + '\n\n**2026-12-11 correction.** The review is complete. ' + active,
                         active + '\n\n**Correction, 2026-12-09.** ' + pause,
                         active + '\n\n> Historical example.\n**2026-12-11 correction.** ' + pause):
            with self.subTest(decision=decision):
                self.declare(decision, heading='Current consumer development — 2026-12-10')
                with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                    check_status(self.root)

    def test_release_and_tree_declarations_across_prose_and_list_items(self):
        active = 'Release work is active.'
        unqualified = 'The current tree is unqualified.'
        for separator in (' ', '\n\n', '\n- '):
            for first, second in ((unqualified, active), (active, unqualified)):
                with self.subTest(separator=separator, first=first):
                    self.declare(('- ' if separator == '\n- ' else '') + first + separator + second)
                    check_status(self.root)
        self.declare('- The review is complete.\n- Release work is paused.')
        check_status(self.root)
        self.declare('Release work is paused. The current tree is the qualified candidate.')
        with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
            check_status(self.root)

    def test_current_tree_predicate_takes_precedence_over_a_pause(self):
        for predicate in ('is now the qualified candidate', 'has been qualified', 'has an undetermined status'):
            with self.subTest(predicate=predicate):
                self.declare('Release work is paused. The current tree ' + predicate + '.')
                with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                    check_status(self.root)
        self.declare('Release work is active. The current tree is now unqualified.')
        check_status(self.root)

    def test_only_a_quoted_paragraph_can_have_a_lazy_continuation(self):
        correction = '**Correction, 2026-12-10.** Release work has resumed. The current tree is the qualified candidate.'
        for quote in ('> ### November notes', '> > ### November notes', '> ---'):
            with self.subTest(quote=quote):
                self.declare('Release work is paused.\n\n' + quote + '\n' + correction)
                with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                    check_status(self.root)
        for quote in ('> November notes', '> ====='):
            with self.subTest(quote=quote):
                self.declare('Release work is paused.\n\n' + quote + '\n' + correction)
                check_status(self.root)

    def test_historical_list_item_owns_its_continuations_only(self):
        history = '**Historical correction, 2026-11-20.** Release work was underway.'
        for first, second in (('- ', '- '), ('1. ', '2. ')):
            with self.subTest(marker=first):
                self.declare(first + history + '\n\n' + second + 'The current tree is unqualified.')
                check_status(self.root)
                self.declare('Release work is active.\n\n' + first + history + '\n\n'
                             + ' ' * len(first) + 'The current tree is unqualified.')
                with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                    check_status(self.root)
                self.declare('Release work is active.\n\n' + first + history + '\n'
                             + ' ' * len(first) + '- The current tree is unqualified.')
                with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                    check_status(self.root)

    def test_top_level_historical_correction_ends_at_the_next_decision(self):
        history = ('Release work is active.\n\n**Historical correction, 2026-11-20.** Earlier review.\n\n'
                   'Release work is paused.')
        self.declare(history)
        with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
            check_status(self.root)
        self.declare(history + '\n\n**Decision, 2026-12-10.** The current tree is unqualified.')
        check_status(self.root)

    def test_qualification_page_must_exist_and_supply_the_machine_record(self):
        page = self.page.with_name('qualification-summary.md')
        self.page.rename(page)
        with self.assertRaises((OSError, ValueError)):
            check_status(self.root)
        self.status.write_text(self.qualified.replace('Docs/results.md', 'Docs/qualification-summary.md'))
        check_status(self.root)
        (page.parent / 'results.json').rename(page.parent / 'manifest-record.json')
        page.write_text('[Portable scope and digest records](manifest-record.json)\n')
        check_status(self.root)
        page.write_text('Archived evidence only.\n')
        with self.assertRaisesRegex(ValueError, 'record'):
            check_status(self.root)
