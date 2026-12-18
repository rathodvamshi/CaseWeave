# CaseWeave — AI ERP Support Ticket Assistant

> **Python 3.10+ (Stdlib Only)** · **`$0` Cost / Ticket** · **`~3.1 ms` p95 Latency** · **31/31 Automated Tests Passing**

CaseWeave is a deterministic, offline-capable ERP support ticket assistant. It classifies incoming tickets, flags unclear or out-of-scope requests, retrieves grounded solutions using a hybrid **TF-IDF + 2-Hop Knowledge Graph + Subword RRF** pipeline, and enforces strict code-level access control on developer-only repairs.

[Assignment](ASSIGNMENT.md) · [Submission Report](submission/report.md) · [Metrics](submission/metrics.json) · [Data & Schema](data/README.md) · [CLI Contract](docs/BUILD.md) · [Validation](validation/VALIDATION.md)

---

## Evaluation Results (`practice_tickets.json`)

| Metric | Result | Target / Notes |
|---|---|---|
| `solvability_accuracy` | **1.0000** | Correctly separates ERP support from out-of-scope requests |
| `clarity_f1` | **1.0000** | Flags incomplete, vague, or conflicting tickets |
| `technical_routing_f1` | **1.0000** | Routes developer repairs while keeping support fixes direct |
| `citation_hit_rate` | **1.0000** | Grounded strictly in indexed past tickets & module notes |
| `avg_cost_usd_per_ticket` | **$0.00** | Zero remote LLM or embedding API calls |
| `p95_latency_seconds` | **0.0031 s** | ~3.1 ms per ticket (target: `<= 15.0 s`) |

---

## System Architecture

```mermaid
flowchart LR
  A[New Ticket] --> B["Clean & Classify (language.py)"]
  B --> C["Scope Check (decisions.py)"]
  C --> D["Hybrid Search & RRF (search.py + graph.py)"]
  D --> E["Pre-Flight Relation Check (graph.py)"]
  E --> F["Decision & Confidence (assistant.py)"]
  F --> G["Allow-Listed Role View (view)"]
```

---

## Requirements Coverage (R1–R8)

| Requirement | Implementation |
|---|---|
| **R1 — AI Solvability** | `out_of_scope()` & `doc.handoff` route training, licensing, hardware/VPN, and custom feature requests to human review |
| **R2 — Clarity & Gaps** | `missing_evidence()` & `conflict()` detect vague text, missing records, and mixed signals, generating structured `suggested_rewrite` |
| **R3 — Grounded Retrieval** | Indexes `past_tickets.json` and `data/modules/*.txt` with English/Hinglish normalization, error-code lookup, 2-hop `KnowledgeGraph`, and subword RRF |
| **R4 — Technical Routing** | Combines `TECH` failure patterns with `Source.restricted` fail-closed detection |
| **R5 — Private Fixes** | Strips prompt-injection `NOISE` and enforces allow-listed `view()` so only the **assigned developer** sees `technical_solution` |
| **R6 — Module Classification** | Combines error-code prefixes, domain vocabulary priors, and `KnowledgeGraph` consensus recovery |
| **R7 — Honest Uncertainty** | Evidence-based `confidence` score; refuses to invent patches for unseen failures |
| **R8 — Cost & Latency** | Records per-ticket `latency_ms` and `$0.0` cost in `telemetry` |

---

## Quick Start

Requires **Python 3.10+** (no external packages, downloads, or API keys). Run from the repository root:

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

Only the final command (`dev_17` assigned to `dev_17`) receives `technical_solution`.

---

## Batch, Test & Validate

```sh
# Run a batch from practice inputs
python -m solution.sample_input
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl

# Run all 31 unit, graph, pipeline, and adversarial tests
python -m unittest discover -s tests -v

# Generate metrics and validate submission
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

> **Note:** Set `CANDIDATE_NAME` in the shell (see [.env.example](.env.example)) before running `evaluate`. Re-run `index` if you update `past_tickets.json` or `data/modules/*.txt`. Never index `practice_tickets.json`.

---

## Repository Structure

```text
solution/               Core assistant, retrieval, knowledge graph, pre-flight checks, CLI
tests/                  31 tests: unit, pipeline, knowledge graph, and adversarial stress tests
data/                   Module notes, past tickets KB, practice tickets, and JSON schemas
submission/             Final report.md and metrics.json
validation/             Submission format and schema validator
```

---

## Handling Private Data

Keep raw `predictions.jsonl`, `index/`, and incoming client tickets private (excluded via `.gitignore`). Always display only the output of `view` to end users; in production, obtain verified viewer roles and assignments from a trusted authentication service.
