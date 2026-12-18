"""Practice evaluation. Only the input object enters the prediction pipeline."""
from __future__ import annotations

import math
from pathlib import Path

from .assistant import predict
from .search import Search


def f1(pairs: list[tuple[bool, bool]]) -> float:
    tp = sum(gold and predicted for gold, predicted in pairs)
    errors = sum(gold != predicted for gold, predicted in pairs)
    return 2 * tp / (2 * tp + errors) if tp or errors else 1.0


def metrics(golds: list[dict], outputs: list[dict]) -> dict:
    if not golds or len(golds) != len(outputs):
        raise ValueError("Expected a prediction for every item in a nonempty dataset.")
    n = len(golds)
    pairs = list(zip(golds, outputs))
    cited = [bool(set(g["relevant_source_ids"]) & {c["id"] for c in p["citations"]})
             for g, p in pairs if g["relevant_source_ids"]]
    scores = {
        "solvability_accuracy": sum(g["solvable_by_ai"] == p["solvable_by_ai"]["value"]
                                   for g, p in pairs) / n,
        "clarity_f1": f1([(not g["is_clear"], not p["clarity"]["is_clear"]) for g, p in pairs]),
        "technical_routing_f1": f1([(g["requires_technical_team"], p["requires_technical_team"])
                                    for g, p in pairs]),
        "citation_hit_rate": sum(cited) / len(cited) if cited else 0.0,
        "avg_cost_usd_per_ticket": math.fsum(p["telemetry"]["cost_usd"] for p in outputs) / n,
    }
    return {k: round(v, 4) for k, v in scores.items()}


def evaluate(rows: list[dict], search: Search, dataset: Path, candidate: str) -> tuple[dict, float]:
    outputs = [predict(row["input"], search) for row in rows]
    scores = metrics([row["gold"] for row in rows], outputs)
    latencies = sorted(p["telemetry"]["latency_ms"] for p in outputs)
    p95_seconds = latencies[math.ceil(0.95 * len(rows)) - 1] / 1000
    return {"schema_version": "1.0", "candidate_name": candidate, "dataset": dataset.name,
            "n_tickets": len(rows), "metrics": scores}, p95_seconds
