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


def check_status(root):
    status = (root / 'RELEASE_STATUS.md').read_text()
    qualified = re.search(r'\*\*Required local qualification is complete\*\* for the [^`]*candidate\s+'
                          r'`([a-f0-9]{40})`\.\s*\[Recorded results\]\(([^)]+)\)', status)
    if not qualified:
        raise ValueError('missing qualified candidate revision and results link')
    record = json.loads((root / qualified[2]).with_suffix('.json').read_text())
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

    current = re.search(r'^## Current [^\n]+\n(.*?)(?=^## |\Z)', status, re.M | re.S)
    if current:
        for paragraph in current[1].split('\n\n'):
            text = ' '.join(paragraph.replace('**', '').split())
            if re.search(r'(?:^|[.!?] )(?:(?:stable (?:[\d.]+ )?)?release'
                         r'(?: (?:work|preparation))?(?: and candidate qualification)? (?:is|are|remains?) paused\b'
                         r'|(?:the )?current (?:development )?(?:tree|branch) is (?:unqualified|not the qualified candidate)\b)',
                         text, re.I):
                return
    raise ValueError('compiled inputs differ from the qualified candidate. Declare current release work paused or the tree unqualified.')


class ReleaseStatusTests(unittest.TestCase):
    def test_current_tree_has_accurate_release_status(self):
        check_status(ROOT)

    def test_candidate_and_changed_tree_controls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('Sources', 'Tests', 'Benchmarks'):
                (root / name).mkdir()
            package = root / 'Package.swift'
            package.write_text('qualified package')
            revision = 'a' * 40
            record = root / 'Docs/results.json'
            record.parent.mkdir()
            manifest = json.dumps({'Package.swift': sha(package)}, sort_keys=True, indent=2) + '\n'
            record.write_text(json.dumps({'sourceCommit': revision, 'sourceManifestSHA256': hashlib.sha256(manifest.encode()).hexdigest()}))
            qualified = f'## Platform coverage\n\n**Required local qualification is complete** for the candidate\n`{revision}`. [Recorded results](Docs/results.md)\n'
            status = root / 'RELEASE_STATUS.md'
            status.write_text(qualified)
            check_status(root)
            package.write_text('changed package')
            with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                check_status(root)
            paused = '## Current consumer development\n\nStable release preparation and candidate qualification are **paused**.\n\n'
            status.write_text(paused + qualified)
            check_status(root)
            status.write_text('## Current development\n\nThe current tree is not the qualified candidate.\n\n' + qualified)
            check_status(root)
            status.write_text(paused.replace('are **paused**', 'are active') + qualified + '\nPreviously release work was paused.\n')
            with self.assertRaisesRegex(ValueError, 'compiled inputs differ'):
                check_status(root)
            status.write_text(paused + qualified.replace(revision, 'b' * 40))
            with self.assertRaisesRegex(ValueError, 'candidate revision'):
                check_status(root)
