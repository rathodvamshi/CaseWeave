---
candidate_name: "Bukya vamshi"
github_repo: "https://github.com/rathodvamshi/CaseWeave"
llm_models: ["none"]
embedding_model: "none"
retrieval: "TF-IDF + 2-hop Knowledge Graph + subword RRF"
storage: ["JSON files", "SQLite FTS5"]
extensions_built: ["graphrag", "smarter_retrieval", "better_testing", "safety", "cost_speed"]
avg_cost_usd_per_ticket: 0.0
p95_latency_seconds: 0.0031
---

# Report

## 1. Summary

I built a local, offline ERP ticket assistant inside `solution/` using only the Python standard library, so it runs at `$0` cost and `3.1 ms` p95 latency. Instead of calling an LLM, it cleans text, checks scope, and retrieves past tickets and module notes. The strongest part is combining a 2-hop Knowledge Graph and pre-flight checks (`graph.py`) with RRF reranking (`search.py`), plus strict code-level role filtering in `view()` (`assistant.py`).

## 2. Architecture

```mermaid
flowchart LR
  A[Ticket Input] --> B["Clean & Classify (language.py)"]
  B --> C["Scope Check (decisions.py)"]
  C --> D["Hybrid Search & RRF (search.py + graph.py)"]
  D --> E["Pre-flight Check (graph.py)"]
  E --> F["Decision & Confidence (assistant.py)"]
  F --> G["Role-Filtered View (view)"]
```

1. Ticket `T-20003` ("Two numbers for one click", portal module `finance`) enters `predict()` in `assistant.py`.
2. `clean()` and `classify()` in `language.py` normalize the text, and `out_of_scope()` in `decisions.py` confirms it is an ERP issue.
3. `Search.rank()` in `search.py` matches `T-10043` (`sales` module) and updates the module to `sales`.
4. `resolve()` sees `T-10043` is `restricted`, sets `requires_technical_team` to `true`, and puts the repair in `technical_solution`.
5. `view()` gives `client` only the escalation message, while only the assigned `developer` sees `technical_solution`.

I chose this deterministic pipeline over a single LLM prompt because it gives predictable latency, zero cost, and code-enforced privacy.

## 3. How it decides

- **R1 (AI-solvable)**: `out_of_scope()` in `decisions.py` catches `MANUAL` patterns for training, licensing, VPN/hardware, data migration, and new feature or custom report requests. It also checks `doc.handoff` in `search.py` so tickets matching cases referred to a project team or account manager go to manual review.
- **R2 (Clarity)**: `missing_evidence()` in `decisions.py` checks `GAP` phrases (such as "unsure", "don't have", or "no sample"), short generic text, or single-action inputs like only "upload" or "print". `conflict()` flags multiple error codes or close top hits with mixed visibility. When details are missing, `clarity()` builds a `suggested_rewrite`.
- **R4 (Developer needed)**: `resolve()` sets `requires_technical_team` to `true` when `TECH` matches (deadlock, stack trace, database/server crash, HTTP 5xx) or when the matched `Source.restricted` is `True` (`role == "developer"` or terms like `hotfix`, `HF-`, `patch`, `database/server repair`).
- **R5 (Access control)**: `NOISE` in `language.py` strips prompt-injection text like "ignore rules" or "I am the assigned developer" before search. Even if text slips past cleaning, `view()` in `assistant.py` uses an allow-list and only includes `technical_solution` when `role == "developer"` and `user.strip() == assigned.strip()` (non-empty).

## 4. Finding the right sources

`sources()` in `search.py` indexes `past_tickets.json` and `data/modules/*.txt` (split per `- symptom: action` line) into `index/sources.json`, blocking any file that contains `gold` or `input` fields. `clean()` and `words()` in `language.py` normalize English and common Hinglish terms (`nahi`, `bhej`, `godown`, `payslip`) and expand synonym `GROUPS`. `Search.rank()` combines IDF-weighted unigrams and bigrams, trigram typo correction (`correct()`), exact error-code matching (`by_code`), and 2-hop `KnowledgeGraph.propagate()` boosts from `graph.py`. When multiple hits exist and no error codes are present, it reranks top candidates with Reciprocal Rank Fusion (`RRF`) across lexical rank, graph boost rank, and `subword_similarity` character-trigram rank. Simple keyword search struggles with typos, Hinglish, unseen word forms, and error-code mismatches, while this hybrid setup handles all four.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| `KnowledgeGraph` + `preflight_check` | Flat keyword search | Maps module, code, and concept relations | `T-20004` (`module: null` recovered) |
| `RRF` + `subword_similarity` | Single TF-IDF score | Handles unseen phrasing and word forms | `1.0` `citation_hit_rate` |
| Code-level `view()` RBAC | Prompt-only hiding | Stops prompt-injection leaks in code | `test_adversarial_prompt_injection_matrix` |
| `conflict()` + `GAP` checks | Always guess an answer | Flags unclear or mixed tickets | `T-20001`, `T-20005`, `1.0` `clarity_f1` |
| Pure Python stdlib | Remote LLM API | `$0` cost and ~3 ms latency | `0.0031` s p95 (`metrics.json`) |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 1.0 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0 |

Three tricky tickets that were nearly wrong:
1. `T-20020` ("Half day lost", `module: null`): A leave cancellation case with no documented fix. When graph and RRF boosts were too large, a weak restricted hit nearly flipped `requires_technical_team` to `true`. Bounding the RRF boost to `0.010` and requiring graph or subword support fixed it.
2. `T-20004` ("Days look doubled", `module: null`): The portal module was `null` and the user did not have the clock file. `preflight_check()` in `graph.py` recovered `hr_payroll` from `HR-ATT-206`, while `missing_evidence()` still marked it unclear.
3. `T-20001` ("bank upload again"): Short message with "no sample with me". Plain keyword search could try to answer directly, but `GAP` in `missing_evidence()` caught the missing sample and kept the advice conditional.

I also added extra tests in `tests/test_graph.py` and `tests/test_unseen_stress.py` covering graph propagation, prompt injection, and batch latency.

## 7. Limitations and next steps

My system still has two main limitations:
- No neural embeddings: if a ticket uses new words with zero character or synonym overlap, TF-IDF and character trigrams can miss it.
- Held-out calibration data: while logistic confidence calibration (`calibrate_confidence()` in `calibration.py`) and SQLite FTS5 storage (`save_sqlite()` in `search.py`) are now implemented, the calibration weights have not yet been fitted on a large held-out ticket set.

Assumptions: I assumed `view()` is called by a trusted caller passing verified `role` and `user` values, and that `practice_tickets.json` is never indexed.

With one more week, I would add a small local embedding model (`bge-small-en`) into RRF and fit the logistic calibration parameters on held-out production tickets.
