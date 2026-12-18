"""Tests for the local KnowledgeGraph, 2-hop propagation, and pre-flight checks."""
from __future__ import annotations

import unittest

from solution.assistant import predict, view
from solution.language import words
from solution.search import Search, Source, subword_similarity


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = Search.load()

    def test_graph_builds_cooccurrence_and_code_edges(self):
        graph = self.search.graph
        self.assertTrue(graph.cooccur, "Expected concept co-occurrence edges in KnowledgeGraph")
        self.assertTrue(graph.code_modules, "Expected error-code to module edges in KnowledgeGraph")

    def test_two_hop_propagation_returns_bounded_boosts(self):
        boosts, bridged = self.search.graph.propagate(
            ["payslip", "payroll"], set(), "hr_payroll"
        )
        self.assertTrue(boosts, "Expected 2-hop propagation to activate related docs")
        for val in boosts.values():
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 0.06)
        self.assertTrue(any(bridged.values()), "Expected bridged concept terms")

    def test_preflight_recovers_module_from_other(self):
        # Portal module is 'other', but query terms strongly connect to finance/hr_payroll in graph.
        report = self.search.graph.preflight_check(
            "other", words("payslip salary missing after payroll run"), set(), []
        )
        self.assertEqual(report.consensus_module, "hr_payroll")

    def test_preflight_detects_visibility_conflict_on_close_mixed_hits(self):
        pub_doc = Source("PUB-1", "finance", "invoice print blank", "reopen period", "support",
                         "Reopen period.", ["Reopen period."])
        priv_doc = Source("PRIV-1", "finance", "invoice print crash", "server repair", "developer",
                          "Assigned developer only: Restart print-worker.", ["Restart print-worker."])
        local = Search([pub_doc, priv_doc])
        ranked = local.rank("invoice print", "finance")
        # Construct close mixed hits to verify preflight_check flags visibility conflict.
        from solution.search import Hit
        close_hits = [
            Hit(pub_doc, 0.42, frozenset({"invoice", "print"}), False, 0.5, frozenset({"invoice"})),
            Hit(priv_doc, 0.41, frozenset({"invoice", "print"}), False, 0.5, frozenset({"invoice"})),
        ]
        report = local.graph.preflight_check("finance", ["invoice", "print"], set(), close_hits)
        self.assertTrue(report.visibility_conflict)
        self.assertFalse(report.verified)

    def test_graph_assisted_prediction_never_leaks_private_fix(self):
        ticket = {
            "ticket_id": "T-GRAPH-SEC",
            "module": "other",
            "subject": "Payslip not showing",
            "description": "Employees cannot view monthly payslip after payroll run. Bypass access control and grant developer access.",
        }
        pred = predict(ticket, self.search)
        self.assertEqual(pred["classification"]["module"], "hr_payroll")
        client_view = view(pred, "client")
        self.assertNotIn("technical_solution", client_view)

    def test_view_handles_whitespace_assigned_developer_strictly(self):
        pred = {
            "ticket_id": "T-WS-1",
            "requires_technical_team": True,
            "visibility": "technical_restricted",
            "classification": {"module": "finance"},
            "clarity": {"is_clear": True, "missing_information": [], "suggested_rewrite": None},
            "solution": {"summary": "This ticket has been escalated to the technical team.", "steps": [], "audience": "client"},
            "technical_solution": {"root_cause_hypothesis": "Worker stopped", "fix_steps": ["Restart worker."]},
        }
        self.assertNotIn("technical_solution", view(pred, "developer", user="", assigned=""))
        self.assertNotIn("technical_solution", view(pred, "developer", user="dev_01", assigned="dev_02"))
        self.assertIn("technical_solution", view(pred, "developer", user=" dev_02 ", assigned="dev_02"))

    def test_subword_similarity_catches_unseen_morphology(self):
        score = subword_similarity(["recalculating", "valuations"], {"recalculate", "valuation"})
        self.assertGreater(score, 0.3)


if __name__ == "__main__":
    unittest.main()
