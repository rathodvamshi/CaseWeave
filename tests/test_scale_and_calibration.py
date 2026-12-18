"""Tests for SQLite FTS5 storage, 1,000-doc scale lookup, and confidence calibration."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from time import perf_counter

from solution.calibration import calibrate_confidence
from solution.search import Search, Source
from solution.store import fts_search, save_sqlite


class ScaleAndCalibrationTests(unittest.TestCase):
    def test_calibrate_confidence_bounds_and_monotonicity(self):
        self.assertEqual(calibrate_confidence(0.0, 0.0, True, False), 0.0)
        low = calibrate_confidence(0.35, 0.02, True, False)
        high = calibrate_confidence(0.85, 0.15, True, True)
        unclear = calibrate_confidence(0.85, 0.15, False, True)
        self.assertLess(low, high)
        self.assertLess(unclear, high)
        self.assertLessEqual(high, 0.98)
        self.assertGreaterEqual(low, 0.0)

    def test_sqlite_fts5_save_and_query_1000_docs(self):
        docs = [
            Source(
                f"T-SCALE-{i}",
                "finance" if i % 2 == 0 else "inventory",
                f"synthetic ticket {i} ledger posting period blocked" if i == 777 else f"routine record {i} status check",
                "reopen posting period" if i == 777 else "standard check",
                "support",
                "Reopen posting period.",
                ["Reopen posting period."],
                "Closed period.",
            )
            for i in range(1000)
        ]
        engine = Search(docs)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "scale.db"
            save_sqlite(docs, engine.graph, db_path)
            self.assertTrue(db_path.exists())
            start = perf_counter()
            hits = fts_search(["ledger", "posting", "period"], db_path=db_path, limit=5)
            elapsed_ms = (perf_counter() - start) * 1000
            self.assertTrue(hits)
            self.assertEqual(hits[0][0], 777)
            self.assertLess(elapsed_ms, 100.0)


if __name__ == "__main__":
    unittest.main()
