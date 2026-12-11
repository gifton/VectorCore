"""Mutations close unowned test-environment gates, including aliases."""
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))


class EnvironmentPolicyTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((CI / 'check_test_environment.py').exists(), 'environment policy is missing')
        self.policy = __import__('check_test_environment')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'Tests').mkdir()
        self.source = self.root / 'Tests/Fixture.swift'
        self.source.write_text('let enabled = ProcessInfo.processInfo.environment["FEATURE"] == "1"\n')
        (self.root / 'activate.py').write_text('env["FEATURE"] = "1"\n')
        (self.root / 'scope.md').write_text('FEATURE: diagnostic fixture only.\n')
        self.controls = {'FEATURE': {'kind': 'gate', 'scope': 'diagnostic fixture only',
                                     'document': 'scope.md', 'activation': 'activate.py', 'value': '1'}}

    def check(self):
        return self.policy.check(self.root, self.controls, {})

    def test_named_tracked_gate_is_accepted(self):
        self.assertEqual(self.check(), [])

    def test_unknown_gate_is_rejected(self):
        self.source.write_text(self.source.read_text().replace('FEATURE', 'NEW_GATE'))
        self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))

    def test_removed_activation_is_rejected(self):
        (self.root / 'activate.py').write_text('env = {}\n')
        self.assertTrue(any('activation' in issue for issue in self.check()))

    def test_comment_or_bare_mention_is_not_activation(self):
        (self.root / 'activate.py').write_text('# env["FEATURE"] = "1"\nprint("FEATURE")\n')
        self.assertTrue(any('activation' in issue for issue in self.check()))

    def test_renaming_only_setter_is_rejected(self):
        (self.root / 'activate.py').write_text('env["RENAMED"] = "1"\n')
        self.assertTrue(any('activation' in issue for issue in self.check()))

    def test_dictionary_alias_and_constant_key_are_discovered(self):
        self.source.write_text('let key = "FEATURE"\nlet snapshot = ProcessInfo.processInfo.environment\n'
                               'let other = snapshot\nlet enabled = other[key] == "1"\n')
        self.assertEqual(self.check(), [])
        self.source.write_text(self.source.read_text().replace('FEATURE', 'NEW_GATE'))
        self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))

    def test_process_info_alias_is_discovered(self):
        self.source.write_text('let info = ProcessInfo.processInfo\nlet env = info.environment\n'
                               'let enabled = env["NEW_GATE"] == "1"\n')
        self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))

    def test_qualified_environment_aliases_retain_their_operations(self):
        declarations = 'let info = ProcessInfo.processInfo\nlet snapshot = info.environment\n'
        for receiver in ('Self.env', 'self.snapshot', 'SomeType.env', 'SomeType.info.environment',
                         'holder.member.snapshot', 'self . info . environment'):
            with self.subTest(receiver=receiver):
                source = declarations + f'let value = {receiver}["NEW_GATE"]\n{receiver}["WRITE"] = "x"\n'
                reads, writes, unresolved = self.policy.discover(source)
                self.assertEqual((reads, writes, unresolved), ({'NEW_GATE'}, {'WRITE'}, set()))
                self.source.write_text(source)
                self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))
                self.assertTrue(self.policy.discover(declarations + f'let count = {receiver}.count')[2])

    def test_qualified_alias_assignment_and_helper_argument(self):
        source = ('let info = ProcessInfo.processInfo\nlet snapshot = Holder.info.environment\n'
                  'let other = self.snapshot\nlet value = Holder.other["FEATURE"]\nconsume(Holder.other)\n')
        self.assertEqual(self.policy.discover(source), ({'FEATURE'}, set(), set()))

    def test_parenthesized_environment_subscript_is_classified(self):
        self.source.write_text('func display(_ pi: ProcessInfo) -> String? { (pi.environment)["UI_THEME"] }')
        self.assertTrue(any('UI_THEME' in issue or 'unresolved environment' in issue for issue in self.check()))

    def test_infix_operator_before_a_grouped_environment_read(self):
        for expression in ('preferred ?? (info.environment)["UI_THEME"]',
                           'preferred ?? ((info.environment))["UI_THEME"]',
                           'preferred == nil ? (info.environment)["UI_THEME"] : preferred'):
            with self.subTest(expression=expression):
                self.source.write_text('import Foundation\nfunc theme(_ preferred: String?, info: ProcessInfo) -> String? {\n'
                                       + expression + '\n}')
                self.assertEqual(self.check(), ['unclassified test environment key: UI_THEME'])

    def test_optional_and_forced_helper_calls_subscript_the_result(self):
        for call in ('configure?', 'configure!'):
            with self.subTest(call=call):
                self.source.write_text('import Foundation\nfunc theme(_ configure: (([String: String]) -> [String: String])?, '
                                       'info: ProcessInfo) -> String? {\n' + call + '(info.environment)["theme"]\n}')
                self.assertEqual(self.check(), [])

    def test_raw_value_of_env_enum_case_is_not_a_dictionary_operation(self):
        for name in ('env', 'environment'):
            with self.subTest(name=name):
                source = f'enum Source: String {{ case {name} }}\nlet choice = Source.{name}\nlet displayed = choice.rawValue'
                self.assertEqual(self.policy.discover(source + f'\nlet text = Source.{name}.rawValue'), (set(), set(), set()))

    def test_cross_file_static_environment_alias_is_qualified_by_its_owner(self):
        (self.root / 'Tests/Preferences.swift').write_text('enum Flags { static let snapshot = ProcessInfo.processInfo.environment }')
        self.source.write_text('let displayed = Flags.snapshot["UI_THEME"]')
        self.assertTrue(any('UI_THEME' in issue for issue in self.check()))
        self.source.write_text('let displayed = Other.snapshot["UI_THEME"]\nconsume(Flags.snapshot)')
        self.assertEqual(self.check(), [])

    def test_static_snapshots_are_visible_in_their_target_and_its_importers(self):
        tests = self.root / 'Tests'
        support = tests / 'VectorCoreTestSupport'
        support.mkdir()
        (support / 'Flags.swift').write_text('import Foundation\npublic enum SharedFlags {\n'
                                            '    public static let snapshot = ProcessInfo.processInfo.environment\n}')
        (support / 'Local.swift').write_text('func local() -> String? { SharedFlags.snapshot["LOCAL_THEME"] }')
        for target, receiver, key in [('ComprehensiveTests', 'SharedFlags.snapshot', 'UI_THEME'),
                                      ('BenchmarkContractTests', 'VectorCoreTestSupport.SharedFlags.snapshot', 'BENCH_THEME')]:
            (tests / target).mkdir()
            (tests / target / 'Read.swift').write_text(f'import VectorCoreTestSupport\nfunc read() -> String? {{ {receiver}["{key}"] }}')
        other = tests / 'OtherTests'
        other.mkdir()
        (other / 'Local.swift').write_text('// import VectorCoreTestSupport\n'
                                          'enum SharedFlags { static let snapshot = ["FIXED": "blue"] }\n'
                                          'let value = SharedFlags.snapshot["FIXED"]')
        self.assertEqual(self.check(), ['unclassified test environment key: ' + key
                                        for key in ('BENCH_THEME', 'LOCAL_THEME', 'UI_THEME')])

    def test_local_type_shadows_only_the_unqualified_imported_dictionary(self):
        tests = self.root / 'Tests'
        support, consumer = tests / 'VectorCoreTestSupport', tests / 'ComprehensiveTests'
        support.mkdir()
        consumer.mkdir()
        (support / 'Flags.swift').write_text('import Foundation\npublic enum Flags {\n'
                                            '    public static let snapshot = ProcessInfo.processInfo.environment\n}')
        (consumer / 'Flags.swift').write_text('enum Flags { static let snapshot = ["LOCAL": "blue"] }')
        (consumer / 'Read.swift').write_text('import VectorCoreTestSupport\nlet local = Flags.snapshot["LOCAL"]\n'
                                            'let shared = VectorCoreTestSupport.Flags.snapshot\n'
                                            'let theme = shared["UI_THEME"]')
        self.assertEqual(self.check(), ['unclassified test environment key: UI_THEME'])

    def test_imported_dictionary_uses_the_complete_owner_and_visible_type_name(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        consumer = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        consumer.mkdir()
        (support / 'Flags.swift').write_text('import Foundation\npublic enum SharedFlags {\n'
                                            '    public static let snapshot = ProcessInfo.processInfo.environment\n}')
        (consumer / 'Defaults.swift').write_text('enum LocalDefaults { static let snapshot = ["theme": "fixed"] }')
        real_read = 'func actual() -> String? { VectorCoreTestSupport.SharedFlags.snapshot["UI_THEME"] }'
        for declaration, receiver, is_environment in (
            ('enum Preview { enum SharedFlags { static let snapshot = ["theme": "fixed"] } }',
             'Preview.SharedFlags', False),
            ('enum Preview { enum SharedFlags { static let snapshot = ProcessInfo.processInfo.environment } }',
             'Preview.SharedFlags', True),
            ('enum Preview { enum Options { enum SharedFlags { static let snapshot = ["theme": "fixed"] } } }',
             'Preview.Options . SharedFlags', False),
            ('typealias SharedFlags = LocalDefaults', 'SharedFlags', False),
            ('typealias SharedFlags = VectorCoreTestSupport.SharedFlags', 'SharedFlags', True),
            ('typealias LiveOptions = VectorCoreTestSupport.SharedFlags', 'LiveOptions', True),
            ('', 'SharedFlags', True),
        ):
            with self.subTest(declaration=declaration, receiver=receiver):
                (consumer / 'Owners.swift').write_text('import Foundation\nimport VectorCoreTestSupport\n' + declaration)
                (consumer / 'Read.swift').write_text('import VectorCoreTestSupport\n' + real_read
                                                     + f'\nfunc theme() -> String? {{ {receiver}.snapshot["theme"] }}')
                keys = ['UI_THEME', 'theme'] if is_environment else ['UI_THEME']
                self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_nominal_aliases_resolve_in_their_declaring_type_and_module(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        client = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        client.mkdir()
        (support / 'Flags.swift').write_text('import Foundation\npublic enum SharedFlags {\n'
                                            '    public static let snapshot = ProcessInfo.processInfo.environment\n}')
        live = 'VectorCoreTestSupport.SharedFlags'
        fixed = 'LocalDefaults'
        control = 'func actual() -> String? { VectorCoreTestSupport.SharedFlags.snapshot["UI_THEME"] }'
        for top, nested in ((live, fixed), (fixed, live)):
            (client / 'Owners.swift').write_text(
                f'import VectorCoreTestSupport\nenum LocalDefaults {{ static let snapshot = ["ALIAS_GATE": "fixed"] }}\n'
                f'typealias SharedFlags = {top}\ntypealias Copy = ComprehensiveTests.SharedFlags\n'
                f'enum Preview {{ typealias SharedFlags = {nested}\n    typealias Forward = SharedFlags }}\n'
                'typealias AliasOfPreview = Preview\n')
            for receiver, owner, in_preview in (
                ('SharedFlags', top, False), ('ComprehensiveTests.SharedFlags', top, False),
                ('Copy', top, False), ('Preview.SharedFlags', nested, False),
                ('ComprehensiveTests.Preview.SharedFlags', nested, False), ('AliasOfPreview.SharedFlags', nested, False),
                ('Preview.Forward', nested, False), ('ComprehensiveTests.Preview.Forward', nested, False),
                ('SharedFlags', nested, True), ('Forward', nested, True), ('ComprehensiveTests.SharedFlags', top, True),
            ):
                with self.subTest(top=top, receiver=receiver, in_preview=in_preview):
                    read = (f'func keys() -> [String?] {{ let copy = {receiver}.snapshot\n'
                            f'    return [{receiver}.snapshot["ALIAS_GATE"], copy["ALIAS_COPY"]] }}')
                    if in_preview:
                        read = f'extension Preview {{ {read} }}'
                    (client / 'Read.swift').write_text(
                        'import Foundation\nimport VectorCoreTestSupport\n'
                        'private enum Cache { static let snapshot = ProcessInfo.processInfo.environment }\n'
                        + control + '\n' + read)
                    keys = ['ALIAS_COPY', 'ALIAS_GATE', 'UI_THEME'] if owner == live else ['UI_THEME']
                    self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_alias_target_is_bound_in_the_file_that_declares_it(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        client = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        client.mkdir()
        (support / 'Flags.swift').write_text('import Foundation\npublic enum SharedFlags {\n'
                                            '    public static let snapshot = ProcessInfo.processInfo.environment\n}')
        (client / 'ARead.swift').write_text(
            'import VectorCoreTestSupport\nprivate enum SharedFlags { static let snapshot = ["LOCAL": "fixed"] }\n'
            'let local = SharedFlags.snapshot["LOCAL"]\nlet value = Options.snapshot["ALIAS_GATE"]\n'
            'let actual = VectorCoreTestSupport.SharedFlags.snapshot["UI_THEME"]')
        for target, keys in (('SharedFlags', ['ALIAS_GATE', 'UI_THEME']), ('Defaults', ['UI_THEME'])):
            with self.subTest(target=target):
                (client / 'ZOwner.swift').write_text('import VectorCoreTestSupport\n'
                                                     'enum Defaults { static let snapshot = ["ALIAS_GATE": "fixed"] }\n'
                                                     f'typealias Options = {target}')
                self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_extension_and_forwarded_static_dictionaries_keep_their_declared_owner(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        client = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        client.mkdir()
        (support / 'Flags.swift').write_text('import Foundation\npublic enum SharedFlags {\n'
                                            '    public static let snapshot = ProcessInfo.processInfo.environment\n}')
        imports = 'import Foundation\nimport VectorCoreTestSupport\n'
        control = 'func control() -> String? { VectorCoreTestSupport.SharedFlags.snapshot["UI_THEME"] }'
        for owner, receiver, live_value in (
            ('extension ProcessInfo', 'ProcessInfo.testSnapshot', 'ProcessInfo.processInfo.environment'),
            ('extension Foundation.ProcessInfo', 'ProcessInfo.testSnapshot', 'ProcessInfo.processInfo.environment'),
            ('extension ProcessInfo', 'Foundation.ProcessInfo.testSnapshot', 'VectorCoreTestSupport.SharedFlags.snapshot'),
            ('extension ProcessInfo', 'ProcessInfo.testSnapshot', 'LocalFlags.live'),
            ('extension ProcessInfo', 'ProcessInfo.testSnapshot', 'ComprehensiveTests.LocalFlags.live'),
            ('enum TestFlags', 'TestFlags.snapshot', 'VectorCoreTestSupport.SharedFlags.snapshot'),
        ):
            for value, keys in ((live_value, ['OWNER_GATE', 'UI_THEME']), ('Defaults.fixed', ['UI_THEME'])):
                for same_file in (False, True):
                    with self.subTest(owner=owner, receiver=receiver, value=value, same_file=same_file):
                        field = receiver.rpartition('.')[2]
                        declarations = ('enum Defaults { static let fixed = ["OWNER_GATE": "fixed"] }\n'
                                        'enum LocalFlags { static let live = ProcessInfo.processInfo.environment }\n'
                                        f'{owner} {{ static let {field} = {value} }}\n')
                        (client / 'Flags.swift').write_text(imports + ('' if same_file else declarations))
                        read = f'func read() -> String? {{ {receiver}["OWNER_GATE"] }}'
                        (client / 'Read.swift').write_text(imports + (declarations if same_file else '')
                                                          + control + '\n' + read)
                        self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_a_foreign_extension_keeps_a_namesake_in_the_current_module(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        client = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        client.mkdir()
        (client / 'Read.swift').write_text('import VectorCoreTestSupport\n'
                                           'func control() -> String? { VectorCoreTestSupport.ActualEnvironment.snapshot["UI_THEME"] }\n'
                                           'func imported() -> String? { VectorCoreTestSupport.SharedFlags.snapshot["IMPORTED"] }\n'
                                           'func read() -> String? { SharedFlags.snapshot["LOCAL"] }')
        environment = 'ProcessInfo.processInfo.environment'
        fixed = '["LOCAL": "fixed"]'
        for extension in ('', 'extension VectorCoreTestSupport.SharedFlags {}\n'):
            for imported, value, keys in ((environment, fixed, ['IMPORTED', 'UI_THEME']),
                                          ('Defaults.fixed', environment, ['LOCAL', 'UI_THEME'])):
                with self.subTest(extension=extension, value=value):
                    (support / 'Flags.swift').write_text('import Foundation\n'
                                                        f'public enum Defaults {{ public static let fixed = {fixed} }}\n'
                                                        f'public enum ActualEnvironment {{ public static let snapshot = {environment} }}\n'
                                                        f'public enum SharedFlags {{ public static let snapshot = {imported} }}')
                    (client / 'Flags.swift').write_text('import Foundation\nimport VectorCoreTestSupport\n' + extension
                                                        + f'enum SharedFlags {{ static let snapshot = {value} }}')
                    self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_stored_dictionary_initializers_keep_their_origin_at_binding_boundaries(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        client = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        client.mkdir()
        (support / 'Flags.swift').write_text('import Foundation\npublic enum SharedFlags {\n'
                                            '    public static let snapshot = ProcessInfo.processInfo.environment\n}')
        (client / 'Read.swift').write_text('import VectorCoreTestSupport\n'
                                           'func control() -> String? { VectorCoreTestSupport.SharedFlags.snapshot["UI_THEME"] }\n'
                                           'func read() -> String? { TestFlags.snapshot["STATE_GATE"] }')
        for initializer, live in (('ProcessInfo.processInfo.environment', True),
                                  ('VectorCoreTestSupport.SharedFlags.snapshot', True),
                                  ('["STATE_GATE": "local"]', False), ('Defaults.fixed', False)):
            for tail in ('', ', retries = 2', ' as [String: String]', ' { didSet {} }', ' { willSet(new) {} }',
                         '\n{ didSet {} }', ' { @inline(never) didSet {} }', '\n{ @inline(never) didSet {} }'):
                with self.subTest(initializer=initializer, tail=tail):
                    (client / 'State.swift').write_text('import Foundation\nimport VectorCoreTestSupport\n'
                                                        'enum Defaults { static let fixed = ["STATE_GATE": "local"] }\n'
                                                        'enum TestFlags { nonisolated(unsafe) static var snapshot = '
                                                        + initializer + tail + ' }')
                    keys = ['STATE_GATE', 'UI_THEME'] if live else ['UI_THEME']
                    self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_forwarded_property_uses_the_enclosing_imported_type_and_the_complete_initializer(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        client = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        client.mkdir()
        live = 'ProcessInfo.processInfo.environment'
        fixed = '["STATE": "fixed"]'
        imports = 'import Foundation\nimport VectorCoreTestSupport\n'
        for nested, local in ((live, fixed), (fixed, live)):
            (support / 'Host.swift').write_text('import Foundation\npublic enum Host { public enum SharedFlags {\n'
                                               f'    public static let snapshot = {nested} }} }}\n'
                                               'public enum Empty {}\n'
                                               f'public enum ActualEnvironment {{ public static let snapshot = {live} }}')
            for owner, initializer, is_live in (
                ('Host', 'SharedFlags.snapshot', nested == live),
                ('Host', 'VectorCoreTestSupport.Host.SharedFlags.snapshot', nested == live),
                ('Empty', 'SharedFlags.snapshot', local == live),
                ('Host', 'ComprehensiveTests.SharedFlags.snapshot', local == live),
                ('Host', f'{live} == [:] ? {fixed} : {fixed}', False),
                ('Host', f'{live}\n    != [:] ? {fixed} : {fixed}', False),
                ('Host', live, True),
            ):
                owner = 'VectorCoreTestSupport.' + owner
                for same_file in (False, True):
                    with self.subTest(nested=nested, owner=owner, initializer=initializer, same_file=same_file):
                        declaration = (f'enum SharedFlags {{ static let snapshot = {local} }}\n'
                                       f'extension {owner} {{ static let selected = {initializer} }}\n')
                        (client / 'Owner.swift').write_text(imports + ('' if same_file else declaration))
                        (client / 'Read.swift').write_text(imports + (declaration if same_file else '')
                                                          + 'func control() -> String? { ActualEnvironment.snapshot["UI_THEME"] }\n'
                                                          + f'func read() -> String? {{ {owner}.selected["STATE"] }}')
                        keys = ['STATE', 'UI_THEME'] if is_live else ['UI_THEME']
                        self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_symbol_imports_leave_the_first_local_nominal_declaration_visible(self):
        support = self.root / 'Tests/VectorCoreTestSupport'
        client = self.root / 'Tests/ComprehensiveTests'
        support.mkdir()
        client.mkdir()
        (support / 'Symbols.swift').write_text('public struct Marker {}\npublic enum Mode {}\n'
                                               'public protocol Named {}\npublic typealias ID = Int\n'
                                               'public let limit = 3\npublic var size: Int { 3 }\npublic func value() {}')
        (client / 'Read.swift').write_text('import Foundation\n'
                                           'func control() -> String? { ProcessInfo.processInfo.environment["UI_THEME"] }\n'
                                           'func read() -> String? { LocalStore.snapshot["STATE_GATE"] }')
        imports = ['import Foundation', 'import class Foundation.ProcessInfo']
        for kind, name in (('struct', 'Marker'), ('enum', 'Mode'), ('protocol', 'Named'), ('typealias', 'ID'),
                           ('let', 'limit'), ('var', 'size'), ('func', 'value')):
            imports.append(f'import Foundation\nimport {kind} VectorCoreTestSupport.{name}')
        for declaration in imports:
            for initializer, keys in (('ProcessInfo.processInfo.environment', ['STATE_GATE', 'UI_THEME']),
                                      ('["STATE_GATE": "fixed"]', ['UI_THEME'])):
                with self.subTest(declaration=declaration, initializer=initializer):
                    (client / 'Definition.swift').write_text(f'{declaration}\nenum LocalStore {{ static let snapshot = {initializer} }}')
                    self.assertEqual(self.check(), ['unclassified test environment key: ' + key for key in keys])

    def test_associated_value_label_is_not_an_enum_case(self):
        source = ('enum Flags {\n    case scenario(id: Int, env: Bool), other\n'
                  '    static let env = ProcessInfo.processInfo.environment\n}\n')
        self.source.write_text(source + 'let value = Flags.env["UI_THEME"]')
        self.assertEqual(self.check(), ['unclassified test environment key: UI_THEME'])

    def test_enum_case_exemptions_stay_in_the_declaring_target(self):
        first = self.root / 'Tests/FirstTests'
        second = self.root / 'Tests/SecondTests'
        first.mkdir()
        second.mkdir()
        (first / 'Settings.swift').write_text('enum Flags { static let env = ProcessInfo.processInfo.environment }')
        (second / 'Settings.swift').write_text('enum Flags: String { case debug, env }\nlet label = Flags.env.rawValue')
        (first / 'Read.swift').write_text('let value = Flags.env["UI_THEME"]')
        self.assertEqual(self.check(), ['unclassified test environment key: UI_THEME'])

    def test_file_private_enum_cases_stay_with_their_owner(self):
        self.source.write_text('private enum Flags { static let env = ProcessInfo.processInfo.environment }\n'
                               'let value = Flags.env["UI_THEME"]')
        (self.root / 'Tests/Other.swift').write_text('fileprivate enum Flags: String { case other, env }\n'
                                                    'let label = Flags.env.rawValue')
        self.assertEqual(self.check(), ['unclassified test environment key: UI_THEME'])

    def test_grouped_receiver_and_subscripted_helper_result(self):
        (self.root / 'Tests/Flags.swift').write_text('enum Flags { static let snapshot = ProcessInfo.processInfo.environment }')
        for receiver in ('Flags.snapshot', '(Flags.snapshot)', '((Flags.snapshot))'):
            with self.subTest(receiver=receiver):
                self.source.write_text('func read() -> String? { return ' + receiver + '["UI_THEME"] }')
                self.assertEqual(self.check(), ['unclassified test environment key: UI_THEME'])
        for argument in ('pi.environment', '(pi.environment)', 'Flags.snapshot'):
            with self.subTest(argument=argument):
                self.source.write_text('func display(_ pi: ProcessInfo) -> String? { configuration(' + argument + ')["theme"] }')
                self.assertEqual(self.check(), [])

    def test_unsupported_dynamic_key_fails_closed(self):
        self.source.write_text('let value = ProcessInfo.processInfo.environment[makeKey()]\n')
        self.assertTrue(any('unresolved' in issue for issue in self.check()))

    def test_getenv_is_not_a_bypass(self):
        self.source.write_text('let enabled = getenv("NEW_GATE") != nil\n')
        self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))

    def test_whitespace_in_process_info_access_is_not_a_bypass(self):
        self.source.write_text('let flag = ProcessInfo . processInfo . environment["NEW_GATE"] == "1"\n')
        self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))

    def test_new_literal_loop_key_is_discovered(self):
        self.source.write_text('for key in ["FEATURE", "NEW_GATE"] {\n'
                               '    let value = ProcessInfo.processInfo.environment[key]\n}\n')
        self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))

    def test_unrecognized_environment_receiver_fails_closed(self):
        self.source.write_text('let flag = ProcessInfo().environment["NEW_GATE"] == "1"\n')
        self.assertTrue(any('unresolved' in issue for issue in self.check()))

    def test_comments_and_literals_are_not_accesses(self):
        self.source.write_text('// ProcessInfo.processInfo.environment["NEW_GATE"]\n'
                               'let text = #"ProcessInfo.processInfo.environment["NEW_GATE"]"#\n')
        self.assertEqual(self.check(), [])

    def test_internal_selector_requires_a_real_setter(self):
        self.controls['FEATURE'] = {'kind': 'internal', 'scope': 'child selection',
                                    'owner': 'activate.py'}
        self.assertEqual(self.check(), [])
        (self.root / 'activate.py').write_text('# FEATURE is set here\n')
        self.assertTrue(any('setter' in issue for issue in self.check()))

    def test_repository_controls_have_tracked_owners(self):
        controls, special = self.policy.load_controls()
        self.assertEqual(self.policy.check(CI.parents[1], controls, special), [])


    def test_qualified_and_split_receivers_are_discovered(self):
        for receiver in ['Foundation.ProcessInfo.processInfo.environment',
                         'ProcessInfo.processInfo\n    .environment',
                         'Foundation . ProcessInfo\n . processInfo . environment']:
            with self.subTest(receiver=receiver):
                self.source.write_text('let enabled = ' + receiver + '["NEW_GATE"] == "1"\n')
                self.assertTrue(any('NEW_GATE' in issue for issue in self.check()))

    def test_unconsumed_alias_reads_fail_closed(self):
        for expression in ['vars.keys.contains("NEW_GATE")', 'vars.count > 0',
                           'vars.first { $0.key == "NEW_GATE" } != nil']:
            with self.subTest(expression=expression):
                self.source.write_text('let vars = ProcessInfo.processInfo.environment\nlet enabled = ' + expression + '\n')
                self.assertTrue(any('unresolved' in issue for issue in self.check()))

    def test_computed_constant_is_not_a_literal_key(self):
        for expression in ['"FEATURE" + "_OTHER"', '"FEATURE"\n + "_OTHER"', '"FEATURE".lowercased()']:
            with self.subTest(expression=expression):
                self.source.write_text('let k = ' + expression + '\nlet enabled = ProcessInfo.processInfo.environment[k] == "1"\n')
                self.assertTrue(any('unresolved' in issue for issue in self.check()))

    def test_shell_setter_must_activate_the_executed_command(self):
        activation = self.root / 'activate.md'
        self.controls['FEATURE']['activation'] = 'activate.md'
        for command in ['echo FEATURE=1 swift test', 'printf FEATURE=1 swift test',
                        'swift test FEATURE=1', 'env FEATURE=1 echo swift test']:
            with self.subTest(command=command):
                activation.write_text('```sh\n' + command + '\n```\n')
                self.assertTrue(any('activation' in issue for issue in self.check()))
        for command in ['FEATURE=1 swift test', 'env FEATURE=1 swift test',
                        'env FEATURE=1 python3 check.py']:
            with self.subTest(command=command):
                activation.write_text('```sh\n' + command + '\n```\n')
                self.assertEqual(self.check(), [])

    def test_workflow_setter_must_be_in_environment_mapping(self):
        activation = self.root / 'activate.yml'
        self.controls['FEATURE']['activation'] = 'activate.yml'
        for source in ['with:\n  FEATURE: "1"\n',
                       'jobs:\n  test:\n    steps:\n      - uses: example/action@v1\n        with:\n          FEATURE: "1"\n',
                       'jobs:\n  test:\n    steps:\n      - run: |\n          env:\n            FEATURE: "1"\n']:
            with self.subTest(source=source):
                activation.write_text(source)
                self.assertTrue(any('activation' in issue for issue in self.check()))
        for source in ['env:\n  FEATURE: "1"\n',
                       'jobs:\n  test:\n    env:\n      FEATURE: "1"\n',
                       'jobs:\n  test:\n    steps:\n      - run: swift test\n        env:\n          FEATURE: "1"\n']:
            with self.subTest(source=source):
                activation.write_text(source)
                self.assertEqual(self.check(), [])

    def test_reviewed_dynamic_site_is_bound_to_source_bytes(self):
        self.source.write_text('func inspect() { let vars = ProcessInfo.processInfo.environment; print(vars.count) }\n')
        special = {'Tests/Fixture.swift': {'inspect:<environment member:count>': {
            'keys': [], 'reason': 'Diagnostic count only',
            'sourceSHA256': hashlib.sha256(self.source.read_bytes()).hexdigest()}}}
        self.assertEqual(self.policy.check(self.root, self.controls, special), [])
        self.source.write_text(self.source.read_text().replace('print(vars.count)', 'if vars.count > 0 { return }'))
        self.assertTrue(any('unresolved' in issue for issue in self.policy.check(self.root, self.controls, special)))

    def test_shared_computed_key_cannot_be_classified_as_literal(self):
        (self.root / 'Tests/Keys.swift').write_text('let key = "FEATURE"\n + "_OTHER"\n')
        self.source.write_text('let value = ProcessInfo.processInfo.environment[key]\n')
        self.assertTrue(any('unresolved' in issue for issue in self.check()))

if __name__ == '__main__':
    unittest.main()
