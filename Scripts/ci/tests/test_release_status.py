"""Check the current release declaration against the qualified compiled-input manifest."""
from dataclasses import dataclass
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
    paragraph_depth = None
    for line in source.splitlines():
        quote = re.match(r'((?: {0,3}>[ \t]?)+)(.*)', line)
        depth, content = (quote[1].count('>'), quote[2]) if quote else (0, line)
        if fence and depth >= fence[0]:
            marker = fence[1]
            if depth == fence[0] and re.fullmatch(r' {0,3}' + marker[0] + '{' + str(len(marker)) + r',}[ \t]*', content):
                fence = None
            continue
        fence = None
        opening = re.match(FENCE, content)
        if opening:
            fence = (depth, opening[1])
            paragraph_depth = None
            lines.append('')
            continue
        block = re.match(HEADING + '|' + RULE, content)
        if not depth and paragraph_depth and content.strip() and not (block or re.match(LIST_MARKER, content)):
            continue  # A lazy continuation is still part of the quoted paragraph.
        continuing = paragraph_depth == depth
        underline = continuing and re.fullmatch(r' {0,3}(?:=+|-+)[ \t]*', content)
        indented_code = not continuing and re.match(r' {4}|\t', content)
        paragraph_depth = None if not content.strip() or block or underline or indented_code else depth
        lines.append('' if depth or indented_code else line)
    return '\n'.join(lines)


RELEASE_SUBJECT = r'(?:stable (?:[\d.]+ )?)?release(?: (?:work|preparation))?(?: and candidate qualification)?'
TREE_SUBJECT = r'(?:the )?current (?:development )?(?:tree|branch)'
SUBJECT = re.compile(rf'(?:(?P<tree>{TREE_SUBJECT})|(?P<release>{RELEASE_SUBJECT}))\b', re.I)
RELEASE_PREDICATE = r'(?:is|are|remains?|has|have|resumes?|continues?|will)'
TREE_PREDICATE = r'(?:is|was|remains?|becomes?|has|contains|includes|adds|uses|qualifies|represents|may|might|could|would)'
COORDINATED = re.compile(r'\s+(?:and|but|yet)\s+'
                         rf'(?=(?:{TREE_SUBJECT}|{RELEASE_SUBJECT}|(?:(?:now|currently|explicitly)\s+)*'
                         rf'(?:{TREE_PREDICATE}|{RELEASE_PREDICATE}))\b)', re.I)
DEPENDENT = re.compile(r'\b(?:(?:that|which|who)\s+(?P<verb>\w+)|'
                       r'whose|where|when|while|until|if|because)\b[^,]*$', re.I)
SINGULAR = re.compile(r'(?:(?:now|currently|explicitly)\s+)*(?:is|was|has|remains|becomes|qualifies|represents)\b', re.I)
RELEASE_VERB = re.compile(RELEASE_PREDICATE + r'\b', re.I)
PAUSED = re.compile(r'(?:is|are|remains?) paused\b', re.I)
MODIFIERS = r'(?:(?:now|currently|already|explicitly)\s+)*'
QUALIFICATION = r'(?:(?:the|a|an)\s+)?(?:(?:unqualified|qualified)(?:\s+candidate)?|candidate)'
STATUS_NOUN = r'(?:(?:a|an|the|no)\s+)?(?:[\w-]+\s+){0,3}(?:status|designation|approval)'
CLAIM_END = r'(?=\s*(?:[,.!?;:]|$)|\s+(?:today|now|for|as|and|but|yet|while|until|because)\b)'
UNQUALIFIED = re.compile(rf'{MODIFIERS}(?:is|remains)\s+{MODIFIERS}(?:unqualified|not the qualified candidate){CLAIM_END}', re.I)
TREE_STATUS = re.compile(rf'{MODIFIERS}(?:(?:is|remains|becomes|represents)\s+{MODIFIERS}(?:{QUALIFICATION}|{STATUS_NOUN})|'
                         rf'has\s+{MODIFIERS}(?:been\s+qualified|{STATUS_NOUN})|qualifies|'
                         rf'(?:may|might|could)\s+{MODIFIERS}be\s+{MODIFIERS}{QUALIFICATION}){CLAIM_END}', re.I)
DATE = r'\d{4}-\d{2}-\d{2}'
LABEL = re.compile(r'\*\*([^*]+)\*\*\s*')
DATED_LABEL = re.compile(r'\b(?:correction|decision|update)\b', re.I)
HISTORICAL = re.compile(r'\b(?:archive[d]?|historical|example|previous)\b', re.I)


def dependent_number(clause):
    match = DEPENDENT.search(clause)
    if not match:
        return None
    verb = (match['verb'] or '').lower()
    if verb in ('are', 'have', 'do', 'were'):
        return 'plural'
    # An uninflected present relative verb can coordinate with "remain", but not "is".
    if (verb and verb not in ('will', 'may', 'might', 'could', 'would', 'can', 'did', 'had')
            and not verb.endswith(('ed', 'ing')) and (not verb.endswith('s') or verb.endswith('ss'))):
        return 'plural'
    return 'dependent'


def decision_header(text):
    """Read the labels together before deciding whether their paragraph is current."""
    date = None
    historical = False
    while label := LABEL.match(text):
        title = label[1]
        stamp = re.search(DATE, title) if DATED_LABEL.search(title) else None
        history_label = HISTORICAL.match(title) or (stamp and HISTORICAL.search(title))
        subject = SUBJECT.match(title)
        predicate = title[subject.end():].lstrip() if subject else ''
        if re.match(rf'(?:{RELEASE_PREDICATE}|{TREE_PREDICATE})\b', predicate, re.I) or not (stamp or history_label):
            break  # Emphasized prose starts the body, including any later historical aside.
        if stamp:
            date = stamp[0]
        if history_label:
            historical = True
        text = text[label.end():]
    return date, historical or bool(HISTORICAL.match(text)), text


@dataclass
class ReleaseDecision:
    date: str
    release_paused: bool | None = None
    tree_unqualified: bool | None = None

    def read(self, paragraph):
        for sentence in re.split(r'(?<=[.!?])\s+|;\s*', paragraph.replace('**', '')):
            subject = None
            dependent = None
            for predicate in COORDINATED.split(sentence):
                declaration = SUBJECT.match(predicate)
                if declaration:
                    subject = declaration.lastgroup
                    predicate = predicate[declaration.end():].lstrip()
                    dependent = None
                elif dependent == 'plural' and SINGULAR.match(predicate):
                    dependent = None  # A singular predicate cannot continue the plural subject.
                owner = None if dependent else subject
                if re.match(r'will\b', predicate, re.I):
                    continue
                dependent = None if predicate.endswith(',') else dependent_number(predicate) or dependent
                if owner == 'release' and RELEASE_VERB.match(predicate):
                    self.release_paused = bool(PAUSED.match(predicate))
                elif owner == 'tree':
                    if UNQUALIFIED.match(predicate):
                        self.tree_unqualified = True
                    elif TREE_STATUS.match(predicate):
                        self.tree_unqualified = False

    def allows_changed_inputs(self):
        return self.tree_unqualified if self.tree_unqualified is not None else self.release_paused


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
    current = ReleaseDecision(heading_date)
    decisions = [current]
    historical_item = None
    for items, text in decision_paragraphs(section[2]):
        if historical_item in items:
            continue
        date, historical, paragraph = decision_header(text)
        if historical:
            historical_item = items[-1] if items else None
            if date and not items:
                current = None  # Subsequent paragraphs belong to this archived decision.
            continue
        if date:
            current = ReleaseDecision(date)
            decisions.append(current)
        if current is not None:
            current.read(paragraph)

    allowed = False
    latest = heading_date
    for decision in decisions:
        result = decision.allows_changed_inputs()
        if result is not None and decision.date >= latest:
            latest, allowed = decision.date, result
    return allowed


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

    def assert_decision(self, text, accepted, heading='Current consumer development'):
        self.declare(text, heading)
        if accepted:
            check_status(self.root)
        else:
            with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                check_status(self.root)

    def test_only_open_quoted_prose_owns_the_following_dated_pause(self):
        active = 'Release work is active. The current tree is the qualified candidate.'
        pause = '**Correction, 2026-12-11.** Release work is paused.'
        for quote, accepted in (
            ('> Earlier decision\n>     supporting detail', False),
            ('> Earlier decision\n> supporting detail', False),
            ('> Earlier decision\n>\n>     supporting detail', True),
            ('> ### Earlier decision', True),
            ('> ~~~text\n> supporting detail', True),
        ):
            with self.subTest(quote=quote):
                self.assert_decision(f'{active}\n\n{quote}\n{pause}', accepted)

    def test_whole_decision_header_controls_its_date_and_history(self):
        active = 'Release work is active. The current tree is the qualified candidate.'
        update = '**Update, 2026-12-11.**'
        archived = '**Archived example.**'
        for labels, accepted in (
            (update, True),
            (f'{update} {archived}', False),
            (f'{archived} {update}', False),
            (f'{update} Archived example.', False),
            ('**Archived update, 2026-12-11.**', False),
        ):
            for marker in ('', '- '):
                with self.subTest(labels=labels, marker=marker):
                    self.assert_decision(f'{active}\n\n{marker}{labels} Release work is paused.', accepted)

    def test_tree_details_preserve_a_declaration_and_status_predicates_update_it(self):
        decision = 'Release work is active. The current tree is unqualified.'
        for predicate, accepted in (
            ('contains the new fixtures', True),
            ('includes the qualification fixtures', True),
            ('has 405 compiled inputs', True),
            ('is now the qualified candidate', False),
            ('has an undetermined status', False),
            ('has been qualified', False),
            ('now represents the qualified candidate', False),
        ):
            with self.subTest(predicate=predicate):
                self.assert_decision(f'{decision} The current tree {predicate}.', accepted)
        self.assert_decision('**The current tree is unqualified.** Historical measurements are recorded below.', True)

    def test_tree_predicates_have_the_same_effect_in_compound_and_separate_sentences(self):
        for fact in ('contains the new fixtures', 'contains the qualification fixtures',
                     'is built from 405 compiled inputs'):
            for status, accepted in (('is now the qualified candidate', False),
                                     ('has an undetermined status', False), ('is unqualified', True)):
                for first, second in ((fact, status), (status, fact)):
                    for join in (' and ', '. The current tree '):
                        with self.subTest(first=first, second=second, join=join):
                            self.assert_decision(f'Release work is paused. The current tree {first}{join}{second}.',
                                                 accepted)
        for first, last, accepted in (('is qualified', 'is unqualified', True),
                                      ('is unqualified', 'is qualified', False)):
            for join in (' but ', '. The current tree '):
                with self.subTest(first=first, join=join):
                    self.assert_decision(f'Release work is active. The current tree {first}{join}{last}.', accepted)
        self.assert_decision('Release work is active. The current tree is unqualified. '
                             'The current tree is built from 405 compiled inputs.', True)

    def test_a_historical_aside_after_a_declaration_preserves_its_verdict(self):
        aside = 'Historical measurements are recorded below.'
        for claim, accepted in (('The current tree is the qualified candidate.', False),
                                ('The current tree is unqualified.', True)):
            for declaration in (claim, f'**{claim}**'):
                for history in (aside, f'**{aside}**'):
                    with self.subTest(declaration=declaration, history=history):
                        self.assert_decision(f'Release work is paused.\n\n{declaration} {history}', accepted)
        self.assert_decision('Release work is active. The current tree is qualified.\n\n'
                             '**Historical correction, 2026-12-11.** **The current tree is unqualified.**', False)

    def test_dated_release_decision_and_decision_headers_have_the_same_precedence(self):
        for label in ('Decision', 'Release decision'):
            for date, accepted in (('2026-12-09', False), ('2026-12-11', True)):
                for prior, decision in (('Release work is active. The current tree is the qualified candidate.',
                                         'The current tree is unqualified.'),
                                        ('Release work is active.', 'Release work is paused.')):
                    with self.subTest(label=label, date=date, decision=decision):
                        self.assert_decision(f'{prior}\n\n**{label}, {date}.** {decision}', accepted,
                                             heading='Current development — 2026-12-10')

    def test_a_status_change_belongs_to_its_current_subject(self):
        qualified = 'Release work is active. The current tree is the qualified candidate.'
        unqualified = 'Release work is active. The current tree is unqualified'
        for joined, separate, accepted in (
            (qualified + ' The current tree contains components that compile and remain unqualified.',
             qualified + ' The components remain unqualified.', False),
            (qualified + ' The current tree contains a component which builds and remains unqualified.',
             qualified + ' The component remains unqualified.', False),
            (unqualified + '; the previous candidate is qualified.',
             unqualified + '. The previous candidate is qualified.', True),
            ('Release work is paused and will remain paused until qualification is complete.',
             'Release work is paused.', True),
            ('Release work is paused and will resume after review.', 'Release work is paused.', True),
            ('Release work will resume after review but is paused.', 'Release work is paused.', True),
            ('Release work is paused. The current tree will be rebuilt and is now the qualified candidate.',
             'Release work is paused. The current tree is now the qualified candidate.', False),
            ('Release work is paused. The current tree will be rebuilt when tests finish but is now the qualified candidate.',
             'Release work is paused. The current tree will be rebuilt when tests finish. The current tree is now the qualified candidate.', False),
            ('Release work is paused. The current tree may already be the qualified candidate.',
             'Release work is paused. The current tree has an undetermined qualification status.', False),
            ('Release work is paused. The current tree will be rebuilt next week.', 'Release work is paused.', True),
            ('Release work is paused. The current tree contains fixtures and is now the qualified candidate.',
             'Release work is paused. The current tree is now the qualified candidate.', False),
            ('Release work is paused. The current tree contains fixtures that pass all tests and is now the qualified candidate.',
             'Release work is paused. The current tree contains fixtures that pass all tests and the current tree is now the qualified candidate.', False),
            ('Release work is paused. The current tree contains fixtures that pass all tests, and is now the qualified candidate.',
             'Release work is paused. The current tree is now the qualified candidate.', False),
            (unqualified + '; the current tree is the qualified candidate.',
             unqualified + '. The current tree is the qualified candidate.', False),
        ):
            for record in (joined, separate):
                with self.subTest(record=record):
                    self.assert_decision(record, accepted)

    def test_only_a_present_status_predicate_changes_the_declared_tree(self):
        qualified = 'Release work is active. The current tree is the qualified candidate.'
        unqualified = 'Release work is active. The current tree is unqualified'
        for joined, separate, accepted in (
            (qualified + ' The current tree includes fixtures whose dependencies build and remain unqualified.',
             qualified + ' The dependencies remain unqualified.', False),
            (qualified + ' The current tree includes an alias that resolves and remains unqualified.',
             qualified + ' The alias remains unqualified.', False),
            (qualified + ' The current tree includes an alias, but the current tree is now unqualified.',
             qualified + ' The current tree is now unqualified.', True),
            (unqualified + ' and may include the qualification fixtures.',
             unqualified + '. The current tree may include the qualification fixtures.', True),
            (unqualified + ' and has qualified dependencies.',
             unqualified + '. The current tree has qualified dependencies.', True),
            (unqualified + ' and has a pending qualification status.',
             unqualified + '. The current tree has a pending qualification status.', False),
            (unqualified + ' and might become the qualified candidate next week.',
             unqualified + '. The current tree might become the qualified candidate next week.', True),
            (unqualified + ' and might be the qualified candidate next week.',
             unqualified + '. The current tree might be the qualified candidate next week.', True),
            (unqualified + ' and may already be the qualified candidate.',
             unqualified + '. The current tree may already be the qualified candidate.', False),
            ('Release work is paused. The current tree will be rebuilt when unit tests finish but is now the qualified candidate.',
             'Release work is paused. The current tree will be rebuilt when unit tests finish. The current tree is now the qualified candidate.', False),
        ):
            for record in (joined, separate):
                with self.subTest(record=record):
                    self.assert_decision(record, accepted)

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
