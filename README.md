# CaseWeave

A fast, offline **AI Support Ticket Assistant** for ERP systems, built using only the Python standard library (`$0` API cost, `~3 ms` p95 latency).

CaseWeave analyzes incoming support tickets, classifies the ERP module, flags unclear or out-of-scope requests, retrieves grounded solutions from past tickets and module notes, and enforces strict code-level access control on developer-only fixes.

[Assignment](ASSIGNMENT.md) · [Data & Schema](data/README.md) · [CLI Contract](docs/BUILD.md) · [Validation](validation/VALIDATION.md) · [Submission Report](submission/report.md)

---

## Key Capabilities

- **Hybrid Retrieval + Knowledge Graph (`solution/search.py`, `solution/graph.py`)**: Combines IDF-weighted unigrams/bigrams, trigram typo correction, exact error-code matching, 2-hop concept propagation (`KnowledgeGraph`), and Reciprocal Rank Fusion (RRF) with subword similarity.
- **Pre-Flight Relation Checks (`solution/graph.py`)**: Verifies module consensus (recovering missing portal modules) and checks visibility boundaries before emitting a response.
- **Honest Uncertainty & Scope Routing (`solution/decisions.py`)**: Separates out-of-scope requests (training, licensing, custom features, hardware/VPN) and flags unclear or conflicting tickets with structured rewrite suggestions.
- **Strict Role-Based Access Control (`solution/assistant.py`)**: Strips prompt-injection attempts and enforces allow-listed `view()` filtering so only the **assigned developer** ever sees `technical_solution`.

---

## Quick Start

Requires **Python 3.10+** (no external packages, downloads, or API keys needed). Run from the repository root:

```sh
python --version
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution predict --input examples/demo.jsonl --output predictions.jsonl
```

Inspect role-filtered views for a technical ticket (`T-90001`):

```sh
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role support
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_08 --assigned-to dev_17
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

Only the final command (`dev_17` assigned to `dev_17`) receives `technical_solution`. See [examples/demo.jsonl](examples/demo.jsonl) for additional demo tickets.

---

## Run a Batch

Provide one [ticket object](data/schema/ticket_input.schema.json) per UTF-8 line:

```sh
python -m solution.sample_input
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution view --predictions predictions.jsonl --ticket-id T-20001 --role support
```

> **Note:** Re-run `index` whenever `data/tickets/past_tickets.json` or `data/modules/*.txt` changes. Never index `practice_tickets.json`.

---

## Test, Evaluate & Validate

```sh
python -m unittest discover -s tests -v
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

- Set `CANDIDATE_NAME` in the shell (see [.env.example](.env.example)) before running `evaluate` to stamp your name in `submission/metrics.json`.
- `evaluate` reports the 5 assignment metrics and nearest-rank 95th-percentile per-ticket latency with the local index loaded.

---

## Repository Structure

```text
solution/               Core assistant, retrieval, knowledge graph, and CLI
tests/                  Unit, pipeline, graph, and adversarial stress tests
data/                   Module notes, past tickets KB, practice set, and schemas
submission/             Final report.md and metrics.json
validation/             Submission format and schema validator
```

---

## Handling Private Data

Keep raw `predictions.jsonl`, `index/`, and incoming client tickets private (already excluded via `.gitignore`). Always display only the output of `view` to end users; in production, obtain verified viewer roles and assignments from a trusted authentication service.
