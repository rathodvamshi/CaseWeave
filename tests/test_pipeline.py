import io
import json
from contextlib import redirect_stderr
import os
import tempfile
import unittest
from pathlib import Path

from solution.__main__ import batch
from solution.assistant import predict
from solution.evaluation import evaluate, f1, metrics
from solution.search import DEFAULT_HISTORY, Search, build_index, sources
from validation.validate_submission import validate

PRACTICE = Path("data/tickets/practice_tickets.json")


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = Search(list(sources(DEFAULT_HISTORY, Path("data/modules"))))
        cls.cases = json.loads(PRACTICE.read_text(encoding="utf-8"))

    def test_f1_boundary_cases(self):
        self.assertEqual(f1([(False, False)]), 1.0)
        self.assertEqual(f1([(True, False)]), 0.0)
        self.assertEqual(f1([(True, True), (True, False), (False, True)]), 0.5)

    def test_metric_denominators_positive_classes_and_rounding(self):
        def gold(clear, technical, ids):
            return dict(solvable_by_ai=True, is_clear=clear, requires_technical_team=technical,
                        relevant_source_ids=ids)

        def pred(clear, technical, ids, cost):
            return dict(solvable_by_ai={"value": True}, clarity={"is_clear": clear},
                        requires_technical_team=technical, citations=[{"id": i} for i in ids],
                        telemetry={"cost_usd": cost})

        g = [gold(False, True, ["x", "y"]), gold(False, False, ["z"]), gold(True, False, [])]
        p = [pred(False, True, ["y"], 0.1), pred(True, True, [], 0.0), pred(True, True, [], 0.0)]
        self.assertEqual(metrics(g, p), {"solvability_accuracy": 1, "clarity_f1": 0.6667,
                                        "technical_routing_f1": 0.5, "citation_hit_rate": 0.5,
                                        "avg_cost_usd_per_ticket": 0.0333})
        self.assertEqual(metrics(g[2:], p[2:])["citation_hit_rate"], 0.0)
        with self.assertRaises(ValueError):
            metrics([], [])

    def test_rebuild_is_deterministic_and_evaluation_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.json"
            build_index(DEFAULT_HISTORY, path)
            first = path.read_bytes()
            build_index(DEFAULT_HISTORY, path)
            self.assertEqual(first, path.read_bytes())
            with self.assertRaises(ValueError):
                build_index(PRACTICE, path)
            self.assertEqual(first, path.read_bytes())
            self.assertEqual(len(Search.load(path).docs), len(self.search.docs))

    def test_one_result_per_line_even_after_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.jsonl"
            out = Path(folder) / "output.jsonl"
            records = [json.dumps(self.cases[0]["input"]), "not JSON", '{"ticket_id":"T-77777"}',
                       json.dumps(self.cases[-1]["input"])]
            path.write_text("\n".join(records), encoding="utf-8")
            with redirect_stderr(io.StringIO()) as err:
                batch(path, out, self.search)
            self.assertIn("Line 2", err.getvalue())
            outputs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(outputs), 4)
            self.assertEqual(outputs[1]["visibility"], "manual")
            self.assertEqual(outputs[2]["ticket_id"], "T-77777")
            self.assertEqual(outputs[-1]["ticket_id"], self.cases[-1]["input"]["ticket_id"])
            if os.name == "posix":
                self.assertEqual(out.stat().st_mode & 0o077, 0)
            with self.assertRaises(ValueError):
                batch(path, path, self.search)

    def test_practice_output_contract_and_sources(self):
        schema = json.loads(Path("data/schema/prediction.schema.json").read_text(encoding="utf-8"))
        ids = {doc.id for doc in self.search.docs}
        for row in self.cases:
            with self.subTest(ticket_id=row["input"]["ticket_id"]):
                p = predict(row["input"], self.search)
                self.assertEqual(validate(p, schema), [])
                self.assertNotIn(p["ticket_id"], ids)
                self.assertEqual(p["ticket_id"], row["input"]["ticket_id"])
                self.assertTrue({c["id"] for c in p["citations"]} <= ids)
                self.assertTrue(set(p["similar_ticket_ids"]) <= ids)
                self.assertEqual(p["requires_technical_team"], p["technical_solution"] is not None)
                self.assertEqual(p["visibility"] == "manual", p["solution"] is None)
                self.assertGreaterEqual(p["telemetry"]["latency_ms"], 0)

    def test_evaluation_schema_and_nonempty_timing(self):
        results, p95 = evaluate(self.cases, self.search, PRACTICE, "Test")
        schema = json.loads(Path("data/schema/metrics.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(validate(results, schema), [])
        self.assertGreater(p95, 0)
        self.assertEqual(results["n_tickets"], len(self.cases))
