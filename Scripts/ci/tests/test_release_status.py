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


def prose(source):
    """Keep Markdown prose and headings, excluding fenced, quoted and indented examples."""
    lines = []
    fence = None
    for line in source.splitlines():
        if fence:
            if re.fullmatch(r' {0,3}' + fence[0] + '{' + str(len(fence)) + r',}[ \t]*', line):
                fence = None
            continue
        opening = re.match(r' {0,3}(`{3,}|~{3,})', line)
        if opening:
            fence = opening[1]
            lines.append('')
        elif re.match(r' {0,3}>| {4}|\t', line):
            lines.append('')
        else:
            lines.append(line)
    return '\n'.join(lines)


RELEASE_SUBJECT = r'(?:stable (?:[\d.]+ )?)?release(?: (?:work|preparation))?(?: and candidate qualification)?'
TREE_SUBJECT = r'(?:the )?current (?:development )?(?:tree|branch)'
DECLARATION = re.compile(r'(?:' + RELEASE_SUBJECT + r'|' + TREE_SUBJECT +
                         r')\s+(?:is|are|remains?|has|have|resumes?|continues?|will)\b', re.I)
PAUSED_OR_UNQUALIFIED = re.compile(
    RELEASE_SUBJECT + r' (?:is|are|remains?) paused\b|' +
    TREE_SUBJECT + r' is (?:unqualified|not the qualified candidate)\b', re.I)


def current_is_paused_or_unqualified(status):
    section = re.search(r'^## Current [^\n]+\n(.*?)(?=^#{1,3} |\Z)', status, re.M | re.S)
    if not section:
        return False
    effective = None
    date = ''
    for paragraph in re.split(r'\n\s*\n', section[1]):
        text = ' '.join(paragraph.split())
        text = re.sub(r'^(?:[-*+]|\d+[.)])\s+', '', text)
        correction = re.match(r'^\*\*(?![^*]*\b(?:archive[d]?|historical|example|previous)\b)'
                              r'(?=[^*]*\b(?:correction|decision|update)\b)[^*]*?'
                              r'(\d{4}-\d{2}-\d{2})[^*]*\*\*\s*', text, re.I)
        if correction:
            if correction[1] < date:
                continue
            text = text[correction.end():]
        elif effective is not None:
            continue
        text = text.replace('**', '')
        if DECLARATION.match(text):
            for sentence in re.split(r'(?<=[.!?])\s+', text):
                if DECLARATION.match(sentence):
                    effective = bool(PAUSED_OR_UNQUALIFIED.match(sentence))
            if correction:
                date = correction[1]
    return effective is True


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

    def declare(self, decision):
        self.package.write_text('changed package')
        self.status.write_text('## Current consumer development\n\n' + decision + '\n\n' + self.qualified)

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
