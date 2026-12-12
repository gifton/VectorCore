"""Observation comparisons must fail closed under normal and optimized Python."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "validation/observe_umap_placement.py"
DRIVER = r'''
import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("placement_observations", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.fixtures = lambda: [("fixture", [[1]], [[2]], [[0, 0]], [[0, 0]], "euclidean")]
calls = 0
def observation(*args):
    global calls
    calls += 1
    result = {key: [0] for key in ("words", "suppliedWords", "indices", "distanceWords", "rowOffsets")}
    if sys.argv[2] != "unchanged" and calls > 1:
        result[sys.argv[2]] = [calls]
    return result
module.run_probe = observation
print(json.dumps(module.words(Path("unused-binary"), Path("unused-output"))))
'''


class PlacementWordObservationTests(unittest.TestCase):
    def run_control(self, optimization, key):
        return subprocess.run([sys.executable, "-B", *optimization, "-c", DRIVER, str(SCRIPT), key],
                              capture_output=True, text=True, timeout=30)

    def test_identical_outputs_produce_receipts_in_every_interpreter_mode(self):
        for flags in ([], ["-O"], ["-OO"]):
            with self.subTest(flags=flags):
                result = self.run_control(flags, "unchanged")
                self.assertEqual(result.returncode, 0, result.stderr)
                receipt = json.loads(result.stdout)
                self.assertEqual(receipt[0]["fixture"], "fixture")
                self.assertEqual(receipt[0]["processes"], 3)

    def test_every_word_or_neighbor_mismatch_fails_in_every_interpreter_mode(self):
        for flags in ([], ["-O"], ["-OO"]):
            for key in ("words", "suppliedWords", "indices", "distanceWords", "rowOffsets"):
                with self.subTest(flags=flags, key=key):
                    result = self.run_control(flags, key)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("fixture", result.stderr)
                    self.assertIn(key, result.stderr)


class PlacementProbeIdentityTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("placement_observations", SCRIPT)
        self.observer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.observer)

    def test_reused_binary_keeps_its_revision_hash_and_output_after_replacement(self):
        observer = self.observer
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            binary = root / "Probe"
            rebuilt = root / "rebuilt"
            revision = "1" * 40
            for path, commit, marker in [(binary, revision, "original"), (rebuilt, "2" * 40, "replacement")]:
                path.write_text(f'#!/bin/sh\nif [ "$1" = "--revision" ]; then echo {commit}; else echo {marker}; fi\n')
                path.chmod(0o755)
            original = binary.read_bytes()
            output = root / "words"
            save = observer.save
            def replace_after_metadata(path, value):
                save(path, value)
                if path.name == "metadata.json":
                    rebuilt.replace(binary)
            def observe(executable, directory):
                return subprocess.check_output([str(executable)], text=True, timeout=10).strip()
            command = observer.command
            def query(args):
                return command(args) if args[1:] == ["--revision"] else "observer host"
            with patch.object(sys, "argv", [str(SCRIPT), "--binary", str(binary), "--mode", "words", "--output", str(output)]), \
                 patch.object(observer, "command", side_effect=query), patch.object(observer, "words", side_effect=observe), \
                 patch.object(observer, "save", side_effect=replace_after_metadata):
                observer.main()
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["revision"], revision)
            self.assertEqual(metadata["binarySHA256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(json.loads((output / "words.json").read_text()), "original")
            self.assertEqual((output / "Probe").read_bytes(), original)
            self.assertEqual((metadata["observerSwift"], metadata["observerXcode"]), ("observer host", "observer host"))

    @unittest.skipUnless(shutil.which("swift"), "requires SwiftPM")
    def test_swiftpm_resolves_the_archived_dependency_under_a_unicode_path(self):
        run = subprocess.run
        with tempfile.TemporaryDirectory(prefix="Résultats") as temp:
            output = Path(temp).resolve()
            def check_manifest(args, **kwargs):
                if args[:2] != ["swift", "build"] or "--show-bin-path" in args:
                    return run(args, **kwargs)
                result = run(["swift", "package", "--package-path", str(output / "consumer"), "dump-package"],
                             capture_output=True, text=True, timeout=90, check=True)
                dependency = json.loads(result.stdout)["dependencies"][0]["fileSystem"][0]["path"]
                self.assertTrue((output / "VectorCore").samefile(dependency))
                return result
            with patch.object(self.observer.subprocess, "run", side_effect=check_manifest):
                self.observer.build(SCRIPT.parents[2], output)


if __name__ == "__main__":
    unittest.main()
