#!/usr/bin/env python3
"""Bounded lexical ownership policy for test environment reads.

Discovers direct accesses, dictionary/process-info aliases, literal constant keys,
and getenv. Dynamic keys require an exact file/expression classification. This is
not interprocedural Swift data-flow analysis; see Docs/Test_Environment_Controls.md.
"""
import ast
import hashlib
import json
from pathlib import Path
import re
import shlex

from swift_lexing import _mask, _unbacktick, _Scopes

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name('test_environment_controls.json')


def literal(text):
    try:
        value = json.loads(text.strip())
        return value if isinstance(value, str) else None
    except (ValueError, TypeError):
        return None


def string_constants(source):
    """Only complete immutable string initializers are literal keys."""
    mask = _unbacktick(_mask(source, keep_interpolations=True))
    constants = {}
    for match in re.finditer(r'\b(let|var)\s+(\w+)\s*(?::\s*String)?\s*=\s*("(?:\\.|[^"\\\n])*")', source):
        if mask[match.start():match.start() + 3] not in ('let', 'var'):
            continue
        tail = mask[match.end():]
        line_tail = tail.split('\n', 1)[0].strip()
        complete = not line_tail or line_tail[0] in ';,}'
        continued = re.match(r'\s*(?:[.+*/%&|^<>=?!-]|as\b|is\b)', tail)
        value = literal(match[3]) if match[1] == 'let' and complete and not continued else None
        name = match[2]
        constants[name] = value if name not in constants or constants[name] == value else None
    return constants


def chain_pattern(name):
    return re.escape(name).replace(r'\.', r'\s*\.\s*')


def qualified_alias(chain, names):
    return any(chain == name or chain.endswith('.' + name) for name in names)


def environment_enum_cases(mask, start):
    """Read the names in a Swift case declaration, skipping associated-value lists."""
    depth = 0
    next_name = True
    for token in re.compile(r'\w+|[(),;{}\n]').finditer(mask, start):
        value = token[0]
        if value == '(':
            depth += 1
        elif value == ')':
            depth -= 1
        elif not depth:
            if value in ';{}' or (value == '\n' and not next_name):
                return
            if next_name and value in ('env', 'environment'):
                yield value
            if value != '\n':
                next_name = value == ','


ACCESS = r'private|fileprivate|internal|package|public|open'
EXPORTED = {'package', 'public', 'open'}
TYPE_ALIAS = re.compile(rf'\b(?:(?P<access>{ACCESS})\s+)?typealias\s+(?P<name>\w+)'
                        r'(?:\s*<[^{};=\n]*>)?\s*=\s*')


class TargetMembers:
    def __init__(self):
        self.types = {}  # Top-level name to its nominal typealias target, or None for a declaration.
        self.dictionaries = set()
        self.enum_cases = set()
        self.exported_dictionaries = set()


def static_receivers(source, target=None, file_types=None):
    """Index local members, same-module members and exported environment dictionaries."""
    dictionaries, cases = set(), set()
    mask = _mask(source)
    types = {match.end() - 1: match for match in re.finditer(
        rf'\b(?:(?P<access>{ACCESS})\s+)?(?:(?:final|indirect)\s+)*'
        r'(?P<kind>enum|struct|class|actor|extension)\s+(?P<name>[\w.]+)[^{}]*?\{', mask)}
    type_aliases = list(TYPE_ALIAS.finditer(mask)) if target is not None else []
    if not types and not type_aliases:
        return dictionaries, cases
    scopes = _Scopes(source)
    if target is not None:
        declarations = [(decl, None) for decl in types.values() if decl['kind'] != 'extension']
        for alias in type_aliases:
            rhs = re.match(r'(\w+(?:\s*\.\s*\w+)*)[ \t]*(?=\n|;|$)', mask[alias.end():])
            declarations.append((alias, re.sub(r'\s+', '', rhs[1]) if rhs else None))
        for declaration, nominal in declarations:
            if scopes.at[declaration.start()] != 0:
                continue
            names = file_types if declaration['access'] in ('private', 'fileprivate') else target.types
            names[declaration['name']] = nominal
    for member in re.finditer(rf'\b(?:(?P<access>{ACCESS})\s+)?static\s+(?:let|var)\s+(?P<property>\w+)(?:\s*:[^=\n]+)?\s*=\s*'
                              r'(?:Foundation\s*\.\s*)?ProcessInfo\s*\.\s*processInfo\s*\.\s*environment\b'
                              r'(?!\s*[.\[])|\bcase\s+(?P<case>\w+)', mask):
        scope = scopes.at[member.start()]
        if scopes.opens[scope] not in types:
            continue
        owners = [types[scopes.opens[i]] for i in sorted(scopes.ancestors[scope]) if scopes.opens[i] in types]
        owner = '.'.join(t['name'] for t in owners) + '.'
        if member['property']:
            names = {owner + member['property']}
            dictionaries.update(names)
        elif owners[-1]['kind'] == 'enum':
            names = {owner + name for name in environment_enum_cases(mask, member.start('case'))}
            cases.update(names)
        else:
            continue
        if (target is None or len(owners) + 1 != len(scopes.ancestors[scope])
                or any(t['access'] in ('private', 'fileprivate') for t in [*owners, member])):
            continue
        (target.dictionaries if member['property'] else target.enum_cases).update(names)
        access = member['access'] or (owners[-1]['access'] if owners[-1]['kind'] == 'extension' else None)
        if (member['property'] and access in EXPORTED
                and all(t['kind'] == 'extension' or t['access'] in EXPORTED for t in owners)):
            target.exported_dictionaries.update(names)
    return dictionaries, cases


def imported_dictionaries(source, targets, local_types):
    """Resolve dictionary declarations from modules imported by this Swift file."""
    result = set()
    if 'import' not in source:
        return result
    for match in re.finditer(r'(?:(@testable)\s+)?\bimport\s+(?:(?:enum|struct|class|actor|typealias)\s+)?'
                             r'(\w+)(?:\s*\.\s*(\w+))?', _mask(source)):
        testable, module, symbol = match.groups()
        if module not in targets:
            continue
        target = targets[module]
        names = target.dictionaries if testable else target.exported_dictionaries
        for name in names:
            owner = name.partition('.')[0]
            if symbol is None or symbol == owner:
                result.add(module + '.' + name)
                if owner not in local_types:
                    result.add(name)
    return result


def dictionary_type_aliases(types, dictionaries):
    """Bind simple nominal aliases to dictionary members of the named Swift type."""
    result = set()
    for alias, owner in types.items():
        seen = {alias}
        while owner and owner not in seen:
            seen.add(owner)
            result.update(alias + name[len(owner):] for name in dictionaries if name.startswith(owner + '.'))
            owner = types.get(owner)
    return result


def subscript_start(mask, receiver):
    """Return the first key position for a direct or parenthesized dictionary subscript."""
    suffix = re.match(r'\s*((?:\)\s*)*)\[', mask[receiver.end():])
    if not suffix:
        return None
    if suffix[1]:
        prefix = mask[:receiver.start()].rstrip()
        for _ in range(suffix[1].count(')')):
            if not prefix.endswith('('):
                return None
            prefix = prefix[:-1].rstrip(' \t')
            # A call's closing parenthesis makes its result the receiver of the subscript.
            # An optional/forced call suffix attaches to its callee. An infix ?? or
            # a ternary ? before the group has no such left-hand attachment.
            callee = re.search(r'(\w+|[)\]}])[>?!]*\Z', prefix)
            if callee and callee[1] not in ('return', 'throw', 'try', 'await', 'if', 'while',
                                            'guard', 'in', 'where', 'case', 'switch'):
                return None
            prefix = prefix.rstrip()
    return receiver.end() + suffix.end()


def discover(source, shared_constants=None, *, static_members=None):
    mask = _unbacktick(_mask(source, keep_interpolations=True))
    constants = dict(shared_constants or {})
    constants.update(string_constants(source))
    info = {'ProcessInfo.processInfo', 'Foundation.ProcessInfo.processInfo'}
    aliases = {'environment', 'env'}
    dictionaries, enum_cases = static_members if static_members is not None else static_receivers(source)
    assignments = []
    for match in re.finditer(r'\b(?:let|var)\s+(\w+)(?:[ \t]*:[^=\n]+)?\s*=\s*', source):
        if mask[match.start():match.start() + 3] not in ('let', 'var'):
            continue
        rhs = re.match(r'\w+(?:\s*\.\s*\w+)*', mask[match.end():])
        if rhs:
            assignments.append((match[1], re.sub(r'\s+', '', rhs[0]), match.end() + rhs.end()))
    for _ in range(len(assignments) + 1):
        prior = (set(info), set(aliases))
        for name, rhs, end in assignments:
            if rhs in enum_cases or re.match(r'\s*\[', mask[end:]):
                continue  # A subscript value is not an alias of the dictionary.
            if qualified_alias(rhs, info):
                info.add(name)
            if rhs in dictionaries or qualified_alias(rhs, aliases) or qualified_alias(rhs, (owner + '.environment' for owner in info)):
                aliases.add(name)
        if prior == (info, aliases):
            break
    snapshots = {name + '.environment' for name in info}
    receivers = sorted(aliases | dictionaries | snapshots, key=len, reverse=True)
    receiver = (r'(?<![\w.])(?:\w+\s*\.\s*)*?(?P<dictionary>'
                + '|'.join(chain_pattern(name) for name in receivers) + r')\b')
    reads, writes, unresolved = set(), set(), set()
    scopes = _Scopes(source)
    loops = []
    for loop in re.finditer(r'\bfor\s+(\w+)\s+in\s*\[', mask):
        end = mask.find(']', loop.end())
        opening = mask.find('{', end)
        try:
            values = json.loads(source[loop.end() - 1:end + 1])
        except ValueError:
            continue
        if opening in scopes.opens and isinstance(values, list) and all(isinstance(v, str) for v in values):
            loops.append((loop[1], opening, scopes.closes[scopes.opens.index(opening)], values))
    def unresolved_site(expression, offset):
        owner = next((scopes.name[i] for i in sorted(scopes.ancestors[scopes.at[offset]], reverse=True) if scopes.name[i]), '<file>')
        return owner + ':' + expression
    for match in re.finditer(r'\bgetenv\s*\(', mask):
        end = mask.find(')', match.end())
        expression = source[match.end():end].strip()
        key = literal(expression) or constants.get(expression)
        if key is None:
            unresolved.add(unresolved_site('getenv:' + expression, match.start()))
        else:
            reads.add(key)
    # Classify the operation on the matched receiver before reviewing unknown members.
    known_members = set()
    for match in re.finditer(receiver, mask):
        spelling = re.sub(r'\s+', '', match[0])
        dictionary = re.sub(r'\s+', '', match['dictionary'])
        if dictionary in dictionaries and spelling not in dictionaries:
            continue
        enum_case = spelling in enum_cases
        property_access = re.search(r'\.\s*environment$', match[0])
        if property_access:
            known_members.add(match.start() + property_access.start())
        if enum_case:
            continue
        key_start = subscript_start(mask, match)
        if key_start is not None:
            end = mask.find(']', key_start)
            expression = source[key_start:end].strip() if end >= 0 else '<unterminated>'
            key = literal(expression) or constants.get(expression)
            write = end >= 0 and bool(re.match(r'\s*=(?!=)', mask[end + 1:]))
            if key is None and not write:
                finite = [values for name, start, stop, values in loops if name == expression and start < match.start() < stop]
                if finite:
                    reads.update(finite[-1])
                else:
                    unresolved.add(unresolved_site(expression, match.start()))
            elif key is not None:
                (writes if write else reads).add(key)
            continue
        rest = mask[match.end():]
        member = re.match(r'\s*\.\s*(\w+)', rest)
        if member:
            unresolved.add(unresolved_site('<environment member:' + member[1] + '>', match.start()))
        elif dictionary in snapshots:
            before = mask[max(0, match.start() - 200):match.start()]
            if re.search(r'\b(?:let|var)\s+\w+(?:\s*:[^=\n]+)?\s*=\s*$', before):
                continue
            unresolved.add(unresolved_site('<environment snapshot>', match.start()))
    for member in re.finditer(r'\.\s*environment\b', mask):
        if member.start() not in known_members and not re.match(r'\s*=(?!=)', mask[member.end():]):
            unresolved.add(unresolved_site('<environment receiver>', member.start()))
    return reads, writes, unresolved


def has_setter(path, key, value=None):
    if not path.is_file():
        return False
    source = path.read_text()
    if key not in source:
        return False
    if path.suffix == '.py':
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return False
        pairs = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                pairs += [(target.slice, node.value) for target in node.targets if isinstance(target, ast.Subscript)]
            elif isinstance(node, ast.Dict):
                pairs += list(zip(node.keys, node.values))
            elif isinstance(node, ast.keyword):
                pairs.append((ast.Constant(node.arg), node.value))
        return any(isinstance(k, ast.Constant) and k.value == key and
                   (value is None or isinstance(v, ast.Constant) and str(v.value) == value) for k, v in pairs)
    if path.suffix == '.swift':
        mask = _mask(source)
        # Subscript assignment or a dictionary literal passed to the child launcher.
        for match in re.finditer(r'\[\s*"' + re.escape(key) + r'"\s*\]\s*=(?!=)|"' + re.escape(key) + r'"\s*:', source):
            anchor = match.start() if source[match.start()] == '[' else match.end() - 1
            if mask[anchor] not in ('[', ':'):
                continue
            tail = source[match.end():].lstrip()
            if value is None or tail.startswith(json.dumps(value)):
                return True
        # A constant-key write such as the child-probe marker.
        if value is None:
            if key in discover(source)[1]:
                return True
            for declaration in re.finditer(r'\blet\s+(\w+)(?:\s*:\s*String)?\s*=\s*"' + re.escape(key) + '"', source):
                if mask[declaration.start():declaration.start() + 3] == 'let' and re.search(r'\[\s*' + declaration[1] + r'\s*\]\s*=(?!=)', mask):
                    return True
        return False
    if path.suffix in ('.yml', '.yaml'):
        # Bounded workflow mapping traversal; ignore scalar run text/action inputs.
        parents = []
        scalar_indent = None
        for line in source.splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            indent = len(line) - len(line.lstrip())
            if scalar_indent is not None and indent > scalar_indent:
                continue
            scalar_indent = None
            while parents and indent <= parents[-1][0]:
                parents.pop()
            match = re.match(r"\s*(?:-\s+)?(['\"]?)([\w-]+)\1:\s*(.*?)\s*$", line)
            if not match:
                continue
            name, setting = match[2], match[3].split(' #', 1)[0].strip()
            ancestry = [entry[1] for entry in parents]
            environment_scope = (ancestry == ['env'] or
                                 len(ancestry) == 3 and ancestry[0] == 'jobs' and ancestry[-1] == 'env' or
                                 len(ancestry) == 4 and ancestry[0] == 'jobs' and ancestry[-2:] == ['steps', 'env'])
            if name == key and environment_scope and (value is None or setting.strip("'\"") == value):
                return True
            if setting.startswith(('|', '>')):
                scalar_indent = indent
            elif not setting or setting.startswith('#'):
                parents.append((indent, name))
        return False
    # Supported shell forms have assignments before an actual swift/python command.
    blocks = re.findall(r'```(?:sh|bash|shell)\n(.*?)```', source, re.S) if path.suffix == '.md' else [source]
    for block in blocks:
        for line in block.splitlines():
            try:
                tokens = shlex.split(line, comments=True)
            except ValueError:
                continue
            if tokens and tokens[0] == 'env':
                tokens = tokens[1:]
            settings = {}
            while tokens and re.match(r'^[A-Za-z_][A-Za-z_0-9]*=', tokens[0]):
                name, setting = tokens.pop(0).split('=', 1)
                settings[name] = setting
            if tokens and tokens[0] in ('swift', 'python3') and key in settings:
                if value is None or settings[key] == value:
                    return True
    return False


def load_controls():
    value = json.loads(MANIFEST.read_text())
    return value['controls'], value['dynamic']


def check(root, controls, special):
    issues = []
    used = set()
    shared = {}
    members_by_target = {}
    tests = root / 'Tests'
    files = []
    for path in sorted(tests.rglob('*.swift')):
        parts = path.relative_to(tests).parts
        target = parts[0] if len(parts) > 1 else ''
        target_members = members_by_target.setdefault(target, TargetMembers())
        source = path.read_text()
        file_types = {}
        local = static_receivers(source, target_members, file_types)
        files.append((path, source, local, file_types, target))
        # Only file-level declarations may supply keys in a different source file.
        values = string_constants(source)
        for match in re.finditer(r'^(?:(?:public|package|internal) )?(?:let|var)\s+(\w+)\b', source, re.M):
            name = match[1]
            value = values.get(name)
            shared[name] = value if name not in shared or shared[name] == value else None
    for path, source, local, file_types, target in files:
        relative = path.relative_to(root).as_posix()
        target_members = members_by_target[target]
        types = target_members.types | file_types
        dictionaries = local[0] | target_members.dictionaries
        if target:
            dictionaries |= {target + '.' + name for name in dictionaries}
        dictionaries |= imported_dictionaries(source, members_by_target, types)
        dictionaries |= dictionary_type_aliases(types, dictionaries)
        members = (dictionaries, local[1] | target_members.enum_cases)
        reads, _, unresolved = discover(source, shared, static_members=members)
        for expression in unresolved:
            entry = special.get(relative, {}).get(expression)
            if (not entry or not entry.get('reason') or not isinstance(entry.get('keys'), list)
                    or entry.get('sourceSHA256') != hashlib.sha256(path.read_bytes()).hexdigest()):
                issues.append(f'{relative}: unresolved environment access {expression}')
            else:
                reads.update(entry['keys'])
        used.update(reads)
    for key in sorted(used):
        entry = controls.get(key)
        if not entry or not entry.get('scope'):
            issues.append(f'unclassified test environment key: {key}')
            continue
        kind = entry.get('kind')
        if kind == 'system':
            if not entry.get('owner'):
                issues.append(f'{key}: system owner missing')
        elif kind == 'internal':
            if not has_setter(root / entry['owner'], key):
                issues.append(f'{key}: internal setter missing in {entry["owner"]}')
        elif kind == 'gate':
            if not has_setter(root / entry['activation'], key, entry['value']):
                issues.append(f'{key}: tracked activation missing in {entry["activation"]}')
            document = root / entry['document']
            if not document.is_file() or key not in document.read_text():
                issues.append(f'{key}: documented scope missing')
        else:
            issues.append(f'{key}: unsupported classification {kind}')
    return issues


if __name__ == '__main__':
    problems = check(ROOT, *load_controls())
    if problems:
        raise SystemExit('\n'.join(problems))
    print('All discovered test environment reads have classified, tracked owners.')
