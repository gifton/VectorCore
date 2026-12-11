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
DIRECT_ENVIRONMENT = r'(?:Foundation\s*\.\s*)?ProcessInfo\s*\.\s*processInfo\s*\.\s*environment\b(?!\s*[.\[])'
PROPERTY_OBSERVER = r'\{\s*(?:@[\w.]+(?:\s*\([^{}]*?\))?\s*)*(?:didSet|willSet)\b'
DICTIONARY_CAST = r'(?:\s+as\s+\[\s*String\s*:\s*String\s*\])?'
FORWARD_PROPERTY = rf'(?P<forward>\w+(?:\s*\.\s*\w+)*){DICTIONARY_CAST}(?=[ \t]*(?:[,}};\n]|$|{PROPERTY_OBSERVER}))'
MEMBER = re.compile(rf'\b(?:(?P<access>{ACCESS})\s+)?static\s+(?:let|var)\s+(?P<property>\w+)'
                    rf'(?:\s*:[^=\n]+)?\s*=\s*(?:(?P<direct>{DIRECT_ENVIRONMENT})|{FORWARD_PROPERTY})'
                    r'|\bcase\s+(?P<case>\w+)')


class TargetMembers:
    def __init__(self):
        self.types = {}  # Nominal path to an alias declaration, or None for a concrete type.
        self.exported_types = {}
        self.enum_cases = set()
        self.properties = {}
        self.exported_properties = {}
        self.extensions = {}


class NominalAlias:
    def __init__(self, spelling, imports):
        self.spelling = spelling
        self.imports = imports
        self.target = None


class StaticProperty:
    def __init__(self, initializer):
        self.initializer = initializer
        self.source = None

    def reads_environment(self):
        prop = self
        seen = set()
        while prop and prop not in seen:
            if prop.initializer in ('ProcessInfo.processInfo.environment', 'Foundation.ProcessInfo.processInfo.environment'):
                return True
            seen.add(prop)
            prop = prop.source
        return False


def dotted(owner, name):
    return owner + '.' + name if owner else name


def continues_expression(tail):
    return tail.lstrip().startswith(tuple('.([=!?&|+-*/%<>^~'))


SWIFT_IMPORT = re.compile(r'(?:(@testable)\s+)?\bimport\s+'
                          r'(?:(?:typealias|struct|class|enum|protocol|actor|let|var|func)\s+)?'
                          r'(\w+)(?:\s*\.\s*(\w+)(?:\s*\.\s*\w+)*)?')


def separate_imports(mask):
    imports = []

    def collect(match):
        imports.append(match.groups())
        return ''.join('\n' if char == '\n' else ' ' for char in match[0])

    declarations = SWIFT_IMPORT.sub(collect, mask)
    return tuple(imports), declarations


def static_receivers(source, target):
    """Collect nominal declarations and members with their file and module visibility."""
    local = TargetMembers()
    imports, mask = separate_imports(_mask(source))
    types = {match.end() - 1: match for match in re.finditer(
        rf'\b(?:(?P<access>{ACCESS})\s+)?(?:(?:final|indirect)\s+)*'
        r'(?P<kind>enum|struct|class|actor|extension)\s+(?P<name>[\w.]+)[^{}]*?\{', mask)}
    aliases = list(TYPE_ALIAS.finditer(mask))
    if not types and not aliases:
        return local, {}, imports
    scopes = _Scopes(source)

    def enclosing(scope):
        return [types[scopes.opens[i]] for i in sorted(scopes.ancestors[scope]) if scopes.opens[i] in types]

    def visible(scope, owners, declaration):
        return (len(owners) + 1 == len(scopes.ancestors[scope])
                and all(t['access'] not in ('private', 'fileprivate') for t in [*owners, declaration]))

    def exported(owners, declaration):
        access = declaration['access']
        if not access and owners and owners[-1]['kind'] == 'extension':
            access = owners[-1]['access']
        return access in EXPORTED and all(t['kind'] == 'extension' or t['access'] in EXPORTED for t in owners)

    declarations = []
    for decl in types.values():
        if decl['kind'] == 'extension':
            local.extensions[decl['name']] = imports
            if decl['access'] not in ('private', 'fileprivate'):
                target.extensions[decl['name']] = imports
        else:
            declarations.append((decl, None))
    for alias in aliases:
        rhs = re.match(r'(\w+(?:\s*\.\s*\w+)*)[ \t]*(?=[\n;}]|$)', mask[alias.end():])
        declarations.append((alias, NominalAlias(re.sub(r'\s+', '', rhs[1]), imports) if rhs else None))
    for declaration, nominal in declarations:
        scope = scopes.at[declaration.start()]
        owners = enclosing(scope)
        if len(owners) + 1 != len(scopes.ancestors[scope]):
            continue
        path = '.'.join(t['name'] for t in [*owners, declaration])
        local.types[path] = nominal
        if visible(scope, owners, declaration):
            target.types[path] = nominal
            if exported(owners, declaration):
                target.exported_types[path] = nominal
    for member in MEMBER.finditer(mask):
        scope = scopes.at[member.start()]
        if scopes.opens[scope] not in types:
            continue
        owners = enclosing(scope)
        owner = '.'.join(t['name'] for t in owners) + '.'
        shared = visible(scope, owners, member)
        if member['property']:
            tail = mask[member.end():].lstrip()
            if continues_expression(tail) or (member['forward'] and tail.startswith('{') and not re.match(PROPERTY_OBSERVER, tail)):
                continue  # An operator, call or subscript produces a different value.
            name = owner + member['property']
            value = re.sub(r'\s+', '', member['direct'] or member['forward'])
            prop = StaticProperty(value)
            local.properties[name] = prop
            if shared:
                target.properties[name] = prop
                if exported(owners, member):
                    target.exported_properties[name] = prop
        elif owners[-1]['kind'] == 'enum':
            names = {owner + name for name in environment_enum_cases(mask, member.start('case'))}
            local.enum_cases.update(names)
            if shared:
                target.enum_cases.update(names)
    return local, {offset: decl['name'] for offset, decl in types.items()}, imports


def extension_owners(module, types, extensions, targets):
    owners = {}
    for spelling, imports in extensions.items():
        root, dot, rest = spelling.partition('.')
        imported = {name for _, name, symbol in imports if symbol in (None, root)}
        if root in types:
            path = dotted(module, spelling)
        elif root == module or root in imported:
            path = spelling
        elif root == 'ProcessInfo' and 'Foundation' in imported:
            path = dotted('Foundation', spelling)
        else:
            origin = next((name for name in sorted(imported) if name in targets and root in targets[name].types), module)
            path = dotted(origin, spelling)
        owners[spelling] = path
        owners[path] = path
        if dot and root in imported and rest.partition('.')[0] not in types:
            owners[rest] = path
    return owners


def declared_path(module, spelling, extensions):
    owner = spelling
    while owner:
        if owner in extensions:
            return extensions[owner] + spelling[len(owner):]
        owner = owner.rpartition('.')[0]
    return dotted(module, spelling)


class NominalMembers:
    """Resolve static members to one module-qualified path, including each nominal typealias."""
    def __init__(self, module, targets, local, owners, imports):
        target = targets[module]
        self.module = module
        self.modules = set(targets) | {name for _, name, _ in imports}
        self.owners = owners
        types = target.types | local.types
        self.extensions = extension_owners(module, types, target.extensions | local.extensions, targets)
        self.types = {self.declared(name) for name in types}
        self.enum_cases = {self.declared(name) for name in target.enum_cases | local.enum_cases}
        self.properties = {self.declared(name): prop for name, prop in (target.properties | local.properties).items()}
        self.declarations = {self.declared(name): prop for name, prop in local.properties.items()}
        self.aliases = {self.declared(name): alias for name, alias in types.items() if alias}

        # An alias may be declared in a different file with its own imports.
        self.imports = {}
        alias_imports = {alias.imports for alias in types.values() if alias}
        for group in alias_imports | {imports}:
            for testable, imported, symbol in group:
                if imported not in targets:
                    continue
                foreign = targets[imported]
                members = foreign.properties if testable else foreign.exported_properties
                extensions = extension_owners(imported, foreign.types, foreign.extensions, targets)
                imported_types = foreign.types if testable else foreign.exported_types
                for name, alias in imported_types.items():
                    root = name.partition('.')[0]
                    if symbol is not None and symbol != root:
                        continue
                    path = declared_path(imported, name, extensions)
                    self.types.add(path)
                    if alias:
                        self.aliases[path] = alias
                    if group == imports:
                        self.imports[imported] = imported
                        self.imports[root] = declared_path(imported, root, extensions)
                for member, prop in members.items():
                    root = member.partition('.')[0]
                    if symbol is None or symbol == root:
                        self.properties[declared_path(imported, member, extensions)] = prop
                        if group == imports:
                            self.imports[imported] = imported
                            self.imports[root] = declared_path(imported, root, extensions)
        for name, alias in local.types.items():
            if alias:
                path = self.declared(name)
                alias.target = self.bind(alias.spelling, path.rpartition('.')[0])

    def declared(self, name):
        return declared_path(self.module, name, self.extensions)

    def bind_properties(self):
        for name, prop in self.declarations.items():
            scope = name.rpartition('.')[0]
            path = self.member_in(prop.initializer, scope) if '.' in prop.initializer else dotted(scope, prop.initializer)
            prop.source = self.properties.get(path)

    def classify_properties(self):
        self.dictionaries = {name for name, prop in self.properties.items() if prop.reads_environment()}
        self.fields = {name.rpartition('.')[2] for name in self.dictionaries | self.enum_cases}

    def bind(self, spelling, scope):
        first, dot, rest = spelling.partition('.')
        if self.module and first == self.module:
            return spelling
        while scope and scope not in self.modules:
            if dotted(scope, first) in self.types:
                return dotted(scope, spelling)
            scope = scope.rpartition('.')[0]
        if dotted(self.module, first) in self.types:
            return dotted(self.module, spelling)
        if first in self.imports:
            return self.imports[first] + dot + rest
        return self.extensions.get(spelling)

    def expand(self, path, visiting=frozenset()):
        owner = ''
        for part in path.split('.'):
            owner = dotted(owner, part)
            alias = self.aliases.get(owner)
            if alias:
                if owner in visiting or alias.target is None:
                    return None
                owner = self.expand(alias.target, visiting | {owner})
                if owner is None:
                    return None
        return owner

    def member_in(self, spelling, enclosing):
        owner, dot, field = spelling.rpartition('.')
        if not dot:
            return None
        path = self.bind(owner, enclosing)
        resolved = self.expand(path) if path else None
        return dotted(resolved, field) if resolved else None

    def member(self, spelling, scopes, position):
        enclosing = '.'.join(self.owners[scopes.opens[i]] for i in sorted(scopes.ancestors[scopes.at[position]])
                             if scopes.opens[i] in self.owners)
        return self.member_in(spelling, self.declared(enclosing) if enclosing else self.module)

    def other_static_member(self, member):
        if member is None or member in self.dictionaries:
            return False
        owner, _, field = member.rpartition('.')
        return (owner in self.types or owner in self.extensions.values()) and field in self.fields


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
    scopes = _Scopes(source)
    if static_members is None:
        target = TargetMembers()
        static_members = NominalMembers('', {'': target}, *static_receivers(source, target))
        static_members.bind_properties()
        static_members.classify_properties()
    constants = dict(shared_constants or {})
    constants.update(string_constants(source))
    info = {'ProcessInfo.processInfo', 'Foundation.ProcessInfo.processInfo'}
    aliases = {'environment', 'env'}
    assignments = []
    for match in re.finditer(r'\b(?:let|var)\s+(\w+)(?:[ \t]*:[^=\n]+)?\s*=\s*', source):
        if mask[match.start():match.start() + 3] not in ('let', 'var'):
            continue
        rhs = re.match(r'\w+(?:\s*\.\s*\w+)*', mask[match.end():])
        if rhs:
            spelling = re.sub(r'\s+', '', rhs[0])
            member = static_members.member(spelling, scopes, match.start())
            assignments.append((match[1], spelling, member, match.end() + rhs.end()))
    for _ in range(len(assignments) + 1):
        prior = (set(info), set(aliases))
        for name, rhs, member, end in assignments:
            if member in static_members.enum_cases or static_members.other_static_member(member) or continues_expression(mask[end:]):
                continue
            if qualified_alias(rhs, info):
                info.add(name)
            if (member in static_members.dictionaries or qualified_alias(rhs, aliases)
                    or qualified_alias(rhs, (owner + '.environment' for owner in info))):
                aliases.add(name)
        if prior == (info, aliases):
            break
    snapshots = {name + '.environment' for name in info}
    dynamic_receivers = aliases | snapshots
    receivers = sorted(dynamic_receivers | static_members.fields, key=len, reverse=True)
    receiver = (r'(?<![\w.])(?:\w+\s*\.\s*)*?(?P<dictionary>'
                + '|'.join(chain_pattern(name) for name in receivers) + r')\b')
    reads, writes, unresolved = set(), set(), set()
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
        resolved = static_members.member(spelling, scopes, match.start())
        enum_case = resolved in static_members.enum_cases
        if resolved not in static_members.dictionaries and not enum_case:
            if dictionary not in dynamic_receivers or static_members.other_static_member(resolved):
                continue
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
        declarations = static_receivers(source, target_members)
        files.append((path, source, target, declarations))
        # Only file-level declarations may supply keys in a different source file.
        values = string_constants(source)
        for match in re.finditer(r'^(?:(?:public|package|internal) )?(?:let|var)\s+(\w+)\b', source, re.M):
            name = match[1]
            value = values.get(name)
            shared[name] = value if name not in shared or shared[name] == value else None
    # Bind each alias in its own file before a reader in any file follows it.
    readers = [(path, source, NominalMembers(target, members_by_target, *declarations))
               for path, source, target, declarations in files]
    for _, _, members in readers:
        members.bind_properties()
    for path, source, members in readers:
        members.classify_properties()
        relative = path.relative_to(root).as_posix()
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
