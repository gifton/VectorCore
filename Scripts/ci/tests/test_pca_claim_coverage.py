from pathlib import Path
import json
import unittest

ROOT = Path(__file__).resolve().parents[3]


class PCAClaimCoverageTests(unittest.TestCase):
    def test_pca_sources_are_whole_file_claim_regions(self):
        sources = {str(path.relative_to(ROOT)) for path in (ROOT / "Sources/VectorCore/LinearAlgebra").glob("PCA*.swift")}
        self.assertIn("Sources/VectorCore/LinearAlgebra/PCA.swift", sources)
        ledger = json.loads((ROOT / "Scripts/ci/claim_ledger.json").read_text())
        regions = {row["path"] for row in ledger["regions"] if row["coverage"] == "whole-file"}
        self.assertEqual(sources - regions, set())
