#!/usr/bin/env python3
"""Regenerate Appendices A and B of the 0.4.0 downstream upgrade list (PR #56 review SW4-1).

Appendix A has one row per top-level 0.4.0 bullet, keyed CL-nn in order. The entry title (the bullet's bold
text, on one line) is the stable anchor: Task and Rows carry over from the committed appendix when the title is
unchanged (or when its first 48 normalized characters still match), otherwise Task is the task ids in the title's
trailing parenthetical and Rows are the rows of this document whose Source names one of those ids. Appendix B lists
every entry whose title starts with "Breaking" with its rows; an entry with no row is listed as `none`, never hidden.
Source keys follow index order when their indexed entries carry over by title. The recorded editorial deferrals
follow explicitly reviewed titles. A new attribution conflict stops regeneration while the previous index is available.
The header's row-count table is recomputed from the sections. `--check` verifies that the guide is current and that
Added, Changed and API entries name existing body rows, with one named exception. `--write` can seed an unmapped entry.
The check also compares task status in the guide with the stabilization state and its dated corrections.
"""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import posixpath
import re
import sys

from workload_cancellation import unsupported_denials, visible_text

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / 'Docs/superpowers/execution/2026-09-18-vectorcore-stabilization/DOWNSTREAM_UPGRADES.md'
CHANGELOG = ROOT / 'CHANGELOG.md'
TASK = r'(?:[A-Z]\d{2}|#\d+|item \d+(?:\.\d+)+)'
SOURCE_TASK = re.compile(r'(?:\b|(?=#))' + TASK + r'(?!\w|\.\d)')
TRAILING_TASKS = re.compile(r'\((' + TASK + r'(?:,\s*' + TASK + r')*)\)\.?\s*$')
H2 = re.compile(r'^ {0,3}##(?=[ \t]|$)(.*?)(?:[ \t]+#+)?[ \t]*$', re.M)
H3 = re.compile(r'^ {0,3}###(?=[ \t]|$)(.*?)(?:[ \t]+#+)?[ \t]*$')
TABLE_HEADER = re.compile(r'^(?P<heading> {0,3}\|?[ \t]*ID[ \t]*\|[^\n]*)\n(?P<rule>[ \t:|-]+)$', re.M)
CELL = r'(?:\\[^\n]|[^\\|\n])*'
# Source precedes Tag in both layouts, including the CB-19 row that omits its Symbols cell.
ROW = re.compile(r'^ {0,3}\|?[ \t]*(?P<id>(?!CL-)[A-Z]+-\d+)[ \t]*\|'
                 rf'(?:{CELL}\|){{2,3}}?(?P<source>{CELL})\|{CELL}\|?[ \t]*$', re.M)
CL_KEY = re.compile(r'\bCL-\d+\b')
# Read Task and Rows from the right so a title written with an unescaped pipe by an older generator can carry over.
APPENDIX_ROW = re.compile(r'^\| (CL-\d+) \| (.*?) \| (.+) \| (.*?) \| (.*?) \|$', re.M)
SECTION_TABLE = re.compile(r'^\| Section \| Rows \|\n\|---\|---\|\n(?:\|.*\|\n)+', re.M)

# O03 removed redundant internal allocations and preserved the public call contract.
ROW_EXEMPTIONS = {('Changed', 'Redundant storage detaches and unused result-array initializations are removed (O03).')}

# PR 78 deferrals. These sources cite specific evidence, independent of the reverse
# mappings in Appendix A. Keep them under manual review even if the counts coincide.
RELEVANCE = ('Two defaulted protocol requirements can bind an existing client method (R01, R05).',
             'Breaking: `SearchResult.computedScore` is replaced by `computedScore(using:)`, and search results now carry relevance scores.')
SCHEMA = 'Breaking (benchmark support products): benchmark report schema 3 and `JSONWriter.toCases` now throws.'
HOSTS = '`VectorCoreBenchmarking` builds on every declared Apple platform, and normalization builds on Intel macOS and Mac Catalyst (T07).'
DEFERRED_SOURCE_TITLES = {
    'BH-05': RELEVANCE,
    'BH-09': ('Breaking: `BatchOperations.pairwiseDistances` no longer takes the GEMM route by default.',
              '`BatchOperations.pairwiseDistances` builds its matrix-route rows one query row at a time.'),
    'BH-12': ('Euclidean and dot-product scores on the optimized types now use one arithmetic.',),
    'BH-13': ("Cosine scores on the optimized types now use one arithmetic, and no longer depend on a candidate's position or on k.",),
    'BH-44': ('Breaking: `TypedBufferPool` has a byte cap and returns lease handles, and the actor pools own their allocations (E04).',
              'MemoryPool bookkeeping and lifetime.'),
    'BH-49': (HOSTS, 'FP16 portability on Intel macOS and Mac Catalyst.'),
    'AB-02': ('Breaking: `StaticDimension` requires only `value`.',),
    'NA-02': ('`ComputeDevice.isSupportedByCore` and `ComputeDevice.coreSupportedDevices`.',),
    'NA-03': RELEVANCE,
    'NA-13': ('Breaking (benchmark support products): `RunFlags`, `CorrectnessOut` and the report initializers (V01, V02).', SCHEMA),
    'BC-01': (SCHEMA, '`Docs/Benchmark_Measurement_Boundaries.md` defines `unverified` per case ID,'),
    'BC-09': (HOSTS,),
    'LM-05': ('`BatchSearchCPUStrategy` and the `cpuStrategy:` parameter of `Operations.findNearestBatch`.',),
}


class AttributionNeedsReview(ValueError):
    """The proposed index cannot establish the attribution of a Source cell."""


class InvalidMigrationSection(ValueError):
    """The 0.4.0 changelog section is missing or ambiguous."""


class MissingDownstreamRows(ValueError):
    """A consumer-facing changelog entry refers to a missing body row."""


@dataclass
class Bullet:
    section: str
    title: str
    body: str

    @property
    def breaking(self):
        return self.title.startswith('Breaking')


def migration_section(changelog):
    """Use the 0.4.0 draft only until its own version heading appears, including when the release is empty."""
    headings = list(H2.finditer(changelog))
    released = [h for h in headings if re.fullmatch(r'\[0\.4\.0\](?: - \d{4}-\d{2}-\d{2})?', h[1].strip())]
    targets = released or [h for h in headings if h[1].strip() == '[Unreleased]']
    if len(targets) != 1:
        raise InvalidMigrationSection('Expected one [0.4.0] heading or, before release, one [Unreleased] heading')
    start = targets[0].start()
    end = next((h.start() for h in headings if h.start() > start), len(changelog))
    return changelog[start:end]


def migration_bullets(changelog):
    text = migration_section(changelog)
    bullets, section, current = [], '', None

    def close():
        nonlocal current
        if current is not None:
            bullets.append(Bullet(current[0], _title(current[1]), current[1]))
            current = None

    for line in text.splitlines():
        if heading := H3.fullmatch(line):
            close()
            section = heading[1].strip()
        elif line.startswith('- '):
            close()
            current = [section, line[2:]]
        elif current is not None and line.startswith('  '):
            current[1] += '\n' + line
        elif current is not None and not line.strip():
            close()
    close()
    return bullets


def _title(body):
    match = re.match(r'\*\*(.+?)\*\*', body, re.S)
    return ' '.join((match.group(1) if match else body.split('\n')[0]).split())


def task_ids(title):
    match = TRAILING_TASKS.search(title)
    return [part.strip() for part in match.group(1).split(',')] if match else []


def normalize(title):
    return re.sub(r'[`*]', '', title).strip().rstrip('.').lower()


def _table_cell(text):
    # A GFM table consumes one backslash before each literal pipe, including inside a code span.
    return text.replace('|', r'\|')


def _source_rows(guide):
    for header in TABLE_HEADER.finditer(guide):
        heading = [c.strip() for c in header['heading'].strip().strip('|').split('|')]
        rule = [c.strip() for c in header['rule'].strip().strip('|').split('|')]
        if (len(heading) not in (5, 6) or heading[-2:] != ['Source', 'Tag'] or len(rule) != len(heading)
                or not all(re.fullmatch(r':?-+:?', cell) for cell in rule)):
            continue
        position = header.end() + 1
        while row := ROW.match(guide, position):
            yield row
            position = row.end() + 1


def _row_cells(line):
    body = line.strip().removeprefix('|').removesuffix('|') + '|'
    return [m[1].strip() for m in re.finditer(rf'({CELL})\|', body)]


def lm09_cancellation_problems(guide, *, required=False):
    rows = [row for row in _source_rows(guide) if row['id'] == 'LM-09']
    if not rows and not required:
        return []
    if len(rows) != 1:
        return ['LM-09: expected one workload limitation row with cancellation evidence']
    cells = _row_cells(rows[0].group())
    if len(cells) != 5:
        return ['LM-09: expected limitation, consumer action, source and tag cells']
    _, limitation, action, source, _ = cells
    notes = re.split(r'(?:<br\s*/?>\s*){2}', limitation, flags=re.I)
    link = '](../../../Performance_Guide.md#measured-workload-envelope-one-host)'
    problems = []
    evidence_notes = [visible_text(note).lower() for note in notes[1:] if link in note]
    if not any(re.search(r'(?:^|(?<=[.!?])\s+)standalone pca cancellation is unverified\.', note)
               and re.search(r'\bnames the (?:euclidean and cosine|cosine and euclidean) tests for standalone '
                             r'knngraph\.bruteforce\b', note) for note in evidence_notes):
        problems.append('LM-09: link the cancellation evidence and identify the unverified standalone PCA contract')

    # The original combined limitation was superseded by BH-68. The dated graph/PCA sentence
    # immediately below it is qualified by the later evidence note. Keep inspecting any added prose.
    historical = ('L04 (manifold and PCA memory/work envelope) is undecided: PCA, UMAP and the other manifold '
                  'algorithms stay synchronous and in-memory with no selected corpus or sample budget and no cancellation contract.')
    if any('BH-68 supersedes the UMAP cancellation limitation.' in note for note in notes[1:]):
        notes[0] = notes[0].removeprefix(historical)
    for index, note in enumerate(notes[:-1]):
        if note.startswith('**2026-12-08 amendment.**'):
            notes[index] = note.replace('PCA and standalone `KNNGraph.bruteForce` still run without cancellation checkpoints.', '', 1)
    for part in [*notes, action, source]:
        problems.extend(f'LM-09: unsupported cancellation claim: {s}' for s in unsupported_denials(part))
    return problems


def _keys_by_row(mappings):
    keys_by_row = defaultdict(list)
    for key, rows in mappings:
        for row_id in rows.split(','):
            keys_by_row[row_id.strip()].append(key)
    return keys_by_row


def _unique_title_keys(pairs):
    """Require unique carry-over identities and CL keys, retaining exact spellings for editorial review."""
    names = Counter(normalize(title) for _, title in pairs)
    keys = Counter(key for key, _ in pairs)
    return {title: key for key, title in pairs if names[normalize(title)] == 1 and keys[key] == 1}


def _rewrite_source_keys(guide, source_rows, entries, previous, carried_keys, previous_titles):
    before = _keys_by_row((key, rows) for key, _, rows in previous.values())
    after = _keys_by_row((key, rows) for key, _, _, rows in entries)
    indexed_keys = {key for key, _, _ in previous.values()}
    proposed_titles = _unique_title_keys([(key, bullet.title) for key, bullet, _, _ in entries])
    problems = []
    parts = []
    offset = 0
    for row in source_rows:
        row_id = row['id']
        source = row['source']
        cited = CL_KEY.findall(source)
        if row_id in DEFERRED_SOURCE_TITLES:
            titles = DEFERRED_SOURCE_TITLES[row_id]
            if (cited != [previous_titles.get(t) for t in titles]
                    or any(t not in proposed_titles for t in titles)):
                problems.append(f"{row_id} Source cites {', '.join(cited) or 'none'}. "
                                f"Both indexes need each exact deferred title with a unique normalized name "
                                f"and key: {titles!r}.")
                continue
            keys = [proposed_titles[t] for t in titles]
        else:
            if not cited:
                continue
            old_keys, keys = before[row_id], after[row_id]
            if old_keys:
                same_entries = len(old_keys) == len(keys) and carried_keys.issuperset(old_keys)
            else:
                # A partial seed index can acquire entries for a row whose citations already name the new keys.
                same_entries = not previous or (cited == keys and indexed_keys.isdisjoint(cited))
            if len(cited) != len(keys) or not same_entries:
                problems.append(f"{row_id} Source cites {', '.join(cited)}. Previous index lists "
                                f"{', '.join(old_keys) or 'none'}. Proposed index lists {', '.join(keys) or 'none'}.")
                continue
        replacements = iter(keys)
        start, end = row.span('source')
        parts.append(guide[offset:start])
        parts.append(CL_KEY.sub(lambda _: next(replacements), source))
        offset = end
    if problems:
        raise AttributionNeedsReview('Review the Source citations and the entries listing each row in Appendix A.\n  '
                                     + '\n  '.join(problems))
    return ''.join(parts) + guide[offset:]


def rows_for_tasks(tasks, sources):
    wanted = set(tasks)
    found = {key for key, source in sources.items() if wanted.intersection(SOURCE_TASK.findall(source))}
    return sorted(found, key=lambda key: (key.split('-')[0], int(key.split('-')[1])))


def _carry_over(guide):
    previous = {}
    titles = []
    appendix = guide[guide.index('## Appendix A.'):guide.index('## Appendix B.')]
    for key, section, title, task, rows in APPENDIX_ROW.findall(appendix):
        title = title.replace(r'\|', '|')
        # Preserve multiplicity before the normalized carry-over dictionary collapses aliases.
        titles.append((key, title))
        if not rows.startswith('none'):
            rows = ', '.join(dict.fromkeys(row.strip() for row in rows.split(',')))
        previous[normalize(title)] = (key, task, rows)
    return previous, _unique_title_keys(titles)


def _lookup(previous, title):
    norm = normalize(title)
    if norm in previous:
        return previous[norm]
    prefix = norm[:48]
    matches = [value for key, value in previous.items() if key[:48] == prefix]
    return matches[0] if len(matches) == 1 else None


def _section_counts(guide):
    counts = []
    for heading, body in zip(re.findall(r'^## (.+)$', guide, re.M), re.split(r'^## .+$', guide, flags=re.M)[1:]):
        rows = sum(1 for _ in _source_rows(body))
        label = heading.split(':')[0].split('.')[0] + '.' if heading[0].isdigit() else heading.split('.')[0] + '.'
        if rows and (heading[0].isdigit() or heading.startswith('Appendix E')):
            counts.append((heading, rows))
    return counts


def _section_label(heading):
    names = {'1': '1. Compile-breaking', '2': '2. Signature changes', '3': '3. Behaviour changes', '4': '4. ABI/layout',
             '5': '5. Performance', '6': '6. New APIs', '7': '7. Benchmarking and C'}
    if heading[0].isdigit():
        return names.get(heading[0], heading.split(':')[0])
    return 'Appendix E. Limitations'


def _check_downstream_rows(entries, sources):
    problems = []
    for key, bullet, _, rows in entries:
        if bullet.section not in {'Added', 'Changed', 'API'}:
            continue
        if rows == 'none' and (bullet.section, bullet.title) in ROW_EXEMPTIONS:
            continue
        missing = [row for row in map(str.strip, rows.split(',')) if row not in sources]
        if missing:
            problems.append(f"{key} ({bullet.section}): {bullet.title} (missing rows: {', '.join(missing) or 'none'})")
    if problems:
        raise MissingDownstreamRows('Appendix A needs a downstream row for each entry:\n  ' + '\n  '.join(problems))


DATED_CORRECTION = re.compile(r'\*\*\d{4}-\d{2}-\d{2}\s+(?:note|amendment|correction|update)\b[^*]*\*\*', re.I)
TASK_ID = r'\b(?P<task>[A-Z]\d{2})\b'
STATUS = r'(?P<status>planned|undecided|pending|open)\b'
STALE_STATUS = (
    re.compile(TASK_ID + r"(?:\)|['’]s\s+status|\s*\([^()]*\))?(?:\s+(?:task|decision))?\s*[:,=]?\s+"
               r'(?:(?:is|was|remains?|stays?|status(?:\s+is)?)\s*:?\s*)?(?:(?:still|currently)\s+)?' + STATUS, re.I),
    re.compile(r'\b' + STATUS + r'\s+(?:task\s+)' + TASK_ID, re.I),
    re.compile(r'\b(?:an?|the) (?:api )?decision is ' + STATUS + r' under ' + TASK_ID, re.I),
)
RESOLVED_STATUS = re.compile(
    TASK_ID + r"(?:['’]s status| closure)?[\s,]+"
    r'(?:(?:is|was|has been|status(?: is)?)\s+)?(?:closed|accepted|resolved)'
    r'(?: as measure-and-document|, disposition [\w-]+)?', re.I)
CLOSURE_LINK = r'\[[^\]\n]+\]\(([^()\s]+)\)'
INTEGRATION_REVISION = r'`([0-9a-f]{7,40})`'
RESOLUTION_CITATION = re.compile(rf'\s+(?:in {CLOSURE_LINK}|at {INTEGRATION_REVISION}|'
                                 rf'\({CLOSURE_LINK}, integration revision {INTEGRATION_REVISION}\))$', re.I)
# The L04 state and closure record the seven-digit abbreviation. Keep the full object available in shallow CI checkouts.
L04_INTEGRATION_COMMIT = '08a3be769f89c1075f469126c9683c4d51174c4b'


def matches_integration_revision(record, citation):
    revision = record.get('integration_revision')
    if not isinstance(revision, str):
        return False
    revision = revision.lower()
    if record['id'] == 'L04' and revision == L04_INTEGRATION_COMMIT[:7]:
        revision = L04_INTEGRATION_COMMIT
    if re.fullmatch(r'[0-9a-f]{40}', revision):
        return revision.startswith(citation.lower())
    return revision == citation.lower()


def accepted_task_problems(guide, state):
    accepted = {task['id']: task for task in state['tasks'] if task['status'] == 'accepted'}
    problems = []

    def resolutions(text):
        resolved = set()
        for clause in re.split(r'(?<=[.!?;])\s+|<br\s*/?>', ' '.join(text.split()), flags=re.I):
            clause = clause.strip().removesuffix('.').removesuffix(';')
            citation = RESOLUTION_CITATION.search(clause)
            decision = clause[:citation.start()] if citation else clause
            match = RESOLVED_STATUS.fullmatch(visible_text(decision))
            if not match:
                continue
            task = match['task'].upper()
            record = accepted.get(task)
            if record is None:
                continue
            links = re.findall(CLOSURE_LINK, decision)
            if citation:
                direct_link, direct_revision, note_link, note_revision = citation.groups()
                if link := direct_link or note_link:
                    links.append(link)
                revision = direct_revision or note_revision
                if revision and not matches_integration_revision(record, revision):
                    continue
            closure = record.get('closure')
            if links and (not closure or any(posixpath.normpath(link) != posixpath.normpath(closure) for link in links)):
                continue
            resolved.add(task)
        return resolved

    def inspect(text, later, location):
        text = ' '.join(visible_text(text).split())
        for pattern in STALE_STATUS:
            for match in pattern.finditer(text):
                task = match['task'].upper()
                if task in accepted and task not in later:
                    problems.append(f"{location}: accepted task {task} described as {match['status'].lower()}")

    blocks = re.split(r'\n[ \t]*\n', guide.strip())
    for index, block in enumerate(blocks):
        if TABLE_HEADER.search(block) or block.lstrip().startswith('|'):
            for line in block.splitlines():
                cells = _row_cells(line)
                for cell in cells:
                    parts = DATED_CORRECTION.split(cell)
                    later = set()
                    for part in reversed(parts[1:]):
                        inspect(part, later, cells[0])
                        later.update(resolutions(part))
                    inspect(parts[0], later, cells[0])
        else:
            following = blocks[index + 1].strip() if index + 1 < len(blocks) else ''
            marker = DATED_CORRECTION.match(following)
            later = resolutions(following[marker.end():]) if marker else set()
            inspect(block, later, f'paragraph {index + 1}')
    return problems


def regenerate(guide, changelog, *, check_rows=False):
    bullets = migration_bullets(changelog)
    previous, previous_titles = _carry_over(guide)
    source_rows = list(_source_rows(guide))
    sources = {row['id']: row['source'] for row in source_rows}
    entries = []
    carried_keys = set()
    for index, bullet in enumerate(bullets, 1):
        carried = _lookup(previous, bullet.title)
        if carried is not None:
            old_key, task, rows = carried
            carried_keys.add(old_key)
        else:
            tasks = task_ids(bullet.title)
            task = ', '.join(tasks) if tasks else 'none'
            mapped = rows_for_tasks(tasks, sources) if tasks else []
            rows = ', '.join(mapped) if mapped else 'none'
        entries.append((f'CL-{index:02d}', bullet, task, rows))
    guide = _rewrite_source_keys(guide, source_rows, entries, previous, carried_keys, previous_titles)
    if check_rows:
        _check_downstream_rows(entries, sources)
    appendix_a = ['## Appendix A. CHANGELOG 0.4.0 entry index (CL keys)', '',
                  'CL keys number the top-level bullets of `CHANGELOG.md` under `[0.4.0]` or, until that heading appears, '
                  '`[Unreleased]`. The entry '
                  'title is the stable anchor (a key moves when an entry is inserted before it). Task and Rows carry over from the '
                  'previous index when the title is unchanged; otherwise Task is the task id in the title and Rows are the rows '
                  'of this document whose Source names it. `none` marks an entry no row carries. Source citations follow '
                  'index order when the same entries carry over and their count matches the citations. Recorded editorial '
                  'deferrals follow their separately reviewed titles. A new attribution conflict requires review before the index is written. Generated by '
                  '`Scripts/ci/downstream_appendices.py`; `Scripts/ci/tests/test_downstream_appendices.py` fails when this text is '
                  'stale.', '',
                  '| Key | Section | Entry (title as written) | Task (commit) | Rows |', '|---|---|---|---|---|']
    for key, bullet, task, rows in entries:
        appendix_a.append(f'| {key} | {_table_cell(bullet.section)} | {_table_cell(bullet.title)} | {task} | {rows} |')
    breaking = [(key, bullet, rows) for key, bullet, task, rows in entries if bullet.breaking]
    unmapped = sum(1 for _, _, rows in breaking if rows == 'none')
    appendix_b = ['## Appendix B. CHANGELOG Breaking lines mapped to rows', '',
                  f'Every top-level 0.4.0 bullet whose title starts with "Breaking" ({len(breaking)} entries); '
                  + (f'{unmapped} ' + ('entry has' if unmapped == 1 else 'entries have') + ' no row and ' + ('is' if unmapped == 1 else 'are') + ' listed as `none`.'
                     if unmapped else 'every one has at least one row.'), '',
                  '| CHANGELOG entry | Title | Rows |', '|---|---|---|']
    for key, bullet, rows in breaking:
        appendix_b.append(f'| {key} | {_table_cell(bullet.title)} | {rows} |')
    head = guide[:guide.index('## Appendix A.')]
    tail = guide[guide.index('## Appendix C.'):]
    text = head + '\n'.join(appendix_a) + '\n\n' + '\n'.join(appendix_b) + '\n\n' + tail
    counts = _section_counts(text)
    table = '| Section | Rows |\n|---|---|\n' + ''.join(f'| {_section_label(h)} | {n} |\n' for h, n in counts)
    return SECTION_TABLE.sub(lambda _: table, text, count=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='exit 1 when the committed guide is stale')
    group.add_argument('--write', action='store_true', help='regenerate the committed guide')
    args = parser.parse_args(argv)
    current = GUIDE.read_text()
    if args.check:
        problems = accepted_task_problems(current, json.loads(GUIDE.with_name('state.json').read_text()))
        problems.extend(lm09_cancellation_problems(current))
        if problems:
            print('\n'.join(problems), file=sys.stderr)
            return 1
    try:
        regenerated = regenerate(current, CHANGELOG.read_text(), check_rows=args.check)
    except (AttributionNeedsReview, MissingDownstreamRows, InvalidMigrationSection) as error:
        print(error, file=sys.stderr)
        return 1
    if args.write:
        GUIDE.write_text(regenerated)
        print('regenerated', GUIDE.relative_to(ROOT))
        return 0
    if regenerated != current:
        for number, (old, new) in enumerate(zip(current.splitlines(), regenerated.splitlines()), 1):
            if old != new:
                old_row, new_row = ROW.fullmatch(old), ROW.fullmatch(new)
                if old_row and new_row and old_row['id'] == new_row['id'] and old_row['source'] != new_row['source']:
                    old = f"{old_row['id']} Source: {old_row['source'].strip()}"
                    new = f"{new_row['id']} Source: {new_row['source'].strip()}"
                print(f'first difference at line {number}:\n  committed:   {old}\n  regenerated: {new}')
                break
        print('DOWNSTREAM_UPGRADES.md is stale; run: python3 Scripts/ci/downstream_appendices.py --write')
        return 1
    print('DOWNSTREAM_UPGRADES.md is current')
    return 0


if __name__ == '__main__':
    sys.exit(main())
