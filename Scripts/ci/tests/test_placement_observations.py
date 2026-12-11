"""Observation comparisons must fail closed under normal and optimized Python."""
import importlib.util
import json
from pathlib import Path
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
    def test_reused_binary_reports_its_build_revision(self):
        spec = importlib.util.spec_from_file_location("placement_observations", SCRIPT)
        observer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(observer)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            binary = root / "Probe"
            revision = "0123456789abcdef" * 2 + "01234567"
            binary.write_text('#!/bin/sh\n[ "$1" = "--revision" ] || exit 2\necho ' + revision + '\n')
            binary.chmod(0o755)
            output = root / "words"
            command = observer.command
            def observed_command(args):
                return command(args) if args[0] == str(binary) else "observer checkout"
            with patch.object(sys, "argv", [str(SCRIPT), "--binary", str(binary), "--mode", "words", "--output", str(output)]), \
                 patch.object(observer, "command", side_effect=observed_command), patch.object(observer, "words", return_value=[]):
                observer.main()
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["revision"], revision)


if __name__ == "__main__":
    unittest.main()
