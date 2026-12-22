"""Reject the direct withMemoryRebound identity closures formerly used by both storage dots.

Lexical check for an implicit or untyped named parameter returned unchanged.
Uses swift_lexing's masking rules. Does not follow aliases, calls or capture lists.
"""
from pathlib import Path
import re
import sys
import unittest

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
from swift_lexing import _mask, _unbacktick

IDENTITY = re.compile(
    r'\bwithMemoryRebound\s*\([^{};]*?(?:\)|,)\s*\{\s*'
    r'(?:(\w+)\s+in\s*)?(?:return\s+)?(?:\$0|\1)\s*;?\s*\}')


def escapes(source):
    code = _unbacktick(_mask(source, keep_interpolations=True))
    return [code.count('\n', 0, match.start()) + 1 for match in IDENTITY.finditer(code)]


class ReboundLifetimeTests(unittest.TestCase):
    def test_controls(self):
        call = 'p.withMemoryRebound(to: Float.self, capacity: n)'
        self.assertEqual(escapes(call + ' { $0 }'), [1])
        self.assertEqual(escapes(call + ' { ptr in\n return /* borrowed */ ptr }'), [1])
        self.assertEqual(escapes('p.withMemoryRebound(to: Double.self, capacity: n, { return $0 })'), [1])
        self.assertEqual(escapes('// ' + call + ' { $0 }'), [])
        self.assertEqual(escapes(call + ' { a in ' + call + ' { b in dot(a, b) } }'), [])

    def test_no_direct_rebound_pointer_returns(self):
        root = CI.parents[1]
        hits = [f'{path.relative_to(root)}:{line}' for path in sorted((root / 'Sources').rglob('*.swift'))
                for line in escapes(path.read_text())]
        self.assertEqual(hits, [], 'Consume the rebound pointer inside its closure')
