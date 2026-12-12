"""The Release observation must reject incomplete measurements and unattributable inputs."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "validation/observe_pca_options.py"
SPEC = importlib.util.spec_from_file_location("pca_observations", SCRIPT)
observer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(observer)


class PCAObservationTests(unittest.TestCase):
    def setUp(self):
        self.result = dict(configuration="release", warmups=1, samples=7, selected=2, rows=500, dimensions=384,
                           fitRows=500, cap=3, mode="target", seed=67, varianceTarget=0.9, fingerprint="12345",
                           lowPowerMode=False, thermalBefore=0, thermalAfter=1, milliseconds=[4, 5, 3, 7, 1, 2, 6])
        self.timing = "  12345  maximum resident set size"

    def test_statistics_and_rejected_measurements(self):
        report = observer.summarize(self.result, self.timing)
        self.assertEqual((report["medianMS"], report["p95NearestRankMS"], report["processPeakRSSBytes"]),
                         (4, 7, 12345))
        for key, values in {"configuration": ["debug"], "warmups": [0], "samples": [6],
                            "milliseconds": [[1] * 6, [1] * 6 + [float("nan")], [1] * 6 + [0], [1] * 6 + [True]],
                            "selected": [0, 4, True, 1.5]}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    observer.summarize(dict(self.result, **{key: value}), self.timing)
        for timing in ("unavailable", "0 maximum resident set size", "-4 maximum resident set size"):
            with self.subTest(timing=timing), self.assertRaises(ValueError):
                observer.summarize(self.result, timing)

    def test_probe_identity_width_types_and_environment(self):
        for field in self.result:
            with self.subTest(missing=field), self.assertRaises(ValueError):
                observer.summarize({key: value for key, value in self.result.items() if key != field}, self.timing)
        for field in ("rows", "dimensions", "fitRows", "cap", "selected", "samples", "warmups", "seed"):
            with self.subTest(noninteger=field), self.assertRaises(ValueError):
                observer.summarize(dict(self.result, **{field: float(self.result[field])}), self.timing)
        for field, values in {"mode": ["missing"], "fingerprint": [1234, "-1", "01", "", str(1 << 64)],
                              "thermalBefore": [True, -1], "thermalAfter": [1.0, 4], "lowPowerMode": [0, "false"],
                              "seed": [68], "varianceTarget": [1, 0.8], "rows": [1], "fitRows": [1],
                              "dimensions": [3], "cap": [0], "warmups": [True], "milliseconds": ["1234567"]}.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    observer.summarize(dict(self.result, **{field: value}), self.timing)
        for mode in ("fixed", "plain", "white"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "retained count"):
                observer.summarize(dict(self.result, mode=mode), self.timing)
            self.assertEqual(observer.summarize(dict(self.result, mode=mode, selected=3), self.timing)["selected"], 3)
        for fingerprint in ("0", str((1 << 64) - 1)):
            self.assertEqual(observer.summarize(dict(self.result, fingerprint=fingerprint), self.timing)["fingerprint"], fingerprint)

    def run_driver(self, defect=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "repo"
            script = root / "Scripts/validation/observe_pca_options.py"
            script.parent.mkdir(parents=True)
            script.write_bytes(SCRIPT.read_bytes())
            (script.parent / "PCAOptionsProbe.swift").write_text("probe")
            package = root / "Package.swift"
            package.write_text("manifest")
            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, timeout=15)
            git("init", "-q")
            git("add", ".")
            git("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "inputs")
            if defect == "tracked": package.write_text("dirty")
            if defect == "untracked": (root / "untracked").touch()
            output = Path(temp) / "observed"
            real_command, real_run = observer.command, subprocess.run
            def command(args, cwd=None):
                if args[0] == "git": return real_command(args, cwd=cwd)
                return "host"
            def run(args, **kwargs):
                if args[0] == "git": return real_run(args, **kwargs)
                if args[:2] == ["swift", "build"]: return
                self.assertEqual(args[:2], ["/usr/bin/time", "-l"])
                rows, dimensions, cap, mode, fit_rows = args[-5:]
                row = dict(self.result, rows=int(rows), dimensions=int(dimensions), cap=int(cap),
                           fitRows=int(fit_rows), mode=mode, selected=2 if mode == "target" else int(cap))
                if defect == "case": row["fitRows"] += 1
                if defect == "source": package.write_text("changed during observation")
                if defect == "endDirty": (root / "untracked-after-build").touch()
                if defect == "revision" and not (root / "changed").exists():
                    (root / "changed").touch()
                    git("add", "changed")
                    git("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "new head")
                kwargs["stdout"].write(json.dumps(row))
                kwargs["stderr"].write(self.timing)
            original_identity = observer.source_identity
            def identity(checkout):
                hashes = original_identity(checkout)
                if defect == "digest" and (output / "environment.json").exists():
                    hashes["Package.swift"] = "changed"
                return hashes
            with patch.object(observer, "source_identity", side_effect=identity), \
                 patch.object(observer, "__file__", str(script)), patch.object(observer, "command", side_effect=command), \
                 patch.object(observer.subprocess, "run", side_effect=run), \
                 patch.object(sys, "argv", [str(script), "--output", str(output)]), contextlib.redirect_stdout(io.StringIO()):
                if defect:
                    message = {"tracked": "clean", "untracked": "clean", "case": "case identity",
                               "source": "changed|clean", "revision": "changed",
                               "endDirty": "changed", "digest": "changed"}[defect]
                    with self.assertRaisesRegex(ValueError, message):
                        observer.main()
                    self.assertFalse((output / "summary.json").exists())
                    if defect in ("tracked", "untracked"):
                        self.assertFalse(output.exists())
                else:
                    observer.main()
                    summary = json.loads((output / "summary.json").read_text())
                    self.assertEqual(summary["environment"]["status"], "")
                    self.assertEqual(summary["environment"], json.loads((output / "environment.json").read_text()))
                    self.assertEqual(len(summary["cases"]), 60)
                    self.assertEqual(len({tuple(r[k] for k in ("rows", "dimensions", "cap", "mode", "fitRows"))
                                          for r in summary["cases"]}), 60)

    def test_driver_retains_status_and_rejects_each_isolated_failure(self):
        for defect in (None, "case", "source", "tracked", "untracked", "revision", "endDirty", "digest"):
            with self.subTest(defect=defect):
                self.run_driver(defect)

    def test_archived_report_retains_clean_status_and_measured_shapes(self):
        archive = SCRIPT.parents[2] / "Docs/reviews/2026-11-30-pca-options/observations.json"
        report = json.loads(archive.read_text())
        self.assertEqual(report["environment"]["status"], "")
        expected = {(n, d, k, mode, n) for n in (500, 5000) for d in (384, 1024)
                    for k in (10, 30, 50) for mode in ("fixed", "target", "plain", "white")}
        expected.update((5000, d, k, mode, 500) for d in (384, 1024) for k in (10, 30, 50)
                        for mode in ("plain", "white"))
        rows = report["cases"]
        self.assertCountEqual([tuple(row[key] for key in ("rows", "dimensions", "cap", "mode", "fitRows"))
                               for row in rows], list(expected))
        for row in rows:
            checked = observer.summarize(row, f"{row['processPeakRSSBytes']} maximum resident set size")
            self.assertEqual(checked, row)
