"""Keep declaration requirements on inferred references from the alpha symbol graph."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("alpha_references", SCRIPTS / "validation/generate_alpha_references.py")
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)
FIXTURE = SCRIPTS / "ci/fixtures/compile-contracts/AlphaFunctionReferences.swift"


class AlphaFunctionReferenceTests(unittest.TestCase):
    def test_real_numeric_member_keeps_declaration_and_extension_constraints(self):
        numeric = {"kind": "conformance", "lhs": "T", "rhs": "Numeric"}
        sendable = {"kind": "conformance", "lhs": "T", "rhs": "Sendable"}
        lookup = {"kind": {"identifier": "swift.method"}, "identifier": {"precise": "lookup"},
                  "pathComponents": ["TriangularMatrix", "at(_:_:)"],
                  "declarationFragments": [{"spelling": "func at(_ i: Int, _ j: Int) -> T?"}],
                  "swiftGenerics": {"constraints": [numeric]}}
        build = dict(lookup, pathComponents=["TriangularMatrix", "buildParallel(size:compute:)"],
                     kind={"identifier": "swift.type.method"}, swiftExtension={"constraints": [sendable, numeric]})
        with tempfile.TemporaryDirectory() as directory:
            graph = Path(directory) / "VectorCore.symbols.json"
            graph.write_text(json.dumps({"symbols": [lookup, build]}))
            cases = generator.expressions([graph])
        self.assertEqual(cases["TriangularMatrix where T: Numeric"], {"self.at", "self.at(_:_:)"})
        self.assertEqual(cases["TriangularMatrix where T: Numeric, T: Sendable"],
                         {"Self.buildParallel", "Self.buildParallel(size:compute:)"})

    def test_retained_client_includes_constrained_alpha_members(self):
        client = FIXTURE.read_text()
        groups = {"TriangularMatrix where T: Numeric": ("Self.init(size:)", "self.at", "self.at(_:_:)", "self.toFullMatrix"),
                  "TriangularMatrix where T: Numeric, T: Sendable": ("Self.buildParallel", "Self.buildParallel(size:compute:)"),
                  "VectorProtocol where Self.Element.RawSignificand: FixedWidthInteger": ("Self.random", "Self.random(in:)")}
        for scalar in ("Float", "Double"):
            owner = f"DimensionStorage where D: StaticDimension, Element == {scalar}, Element: BinaryFloatingPoint, Element: SIMDScalar"
            groups[owner] = ("Self.random", "Self.random(in:)")
        for owner, spellings in groups.items():
            with self.subTest(owner=owner):
                block = client.split("extension " + owner + " {\n", 1)[1].split("\n}", 1)[0].splitlines()
                self.assertTrue(all("        let _ = " + expr in block for expr in spellings))

    def test_unexpected_compiler_rejection_stops_generation(self):
        source = Path("Consumer.swift")
        code = "extension TriangularMatrix {\n    let _ = self.at\n}"
        location = str(source.resolve()) + ":2:15: error: "
        rejected, reasons = generator.rejected_by_alpha(source, code, location + "ambiguous use of 'at'")
        self.assertEqual(rejected, {("TriangularMatrix", "self.at")})
        self.assertEqual(reasons, {"ambiguous": 1})
        with self.assertRaisesRegex(ValueError, "unsupported generated reference"):
            generator.rejected_by_alpha(source, code, location + "referencing 'at' requires that 'T' conform to 'Numeric'")
