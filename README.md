# CaseWeave

A local command-line assistant for ERP support tickets. It searches resolved cases and module notes, proposes documented next steps, flags missing details and routes technical repairs to an assigned developer.

[Original assignment](ASSIGNMENT.md) · [Input and knowledge base](data/README.md) · [Command contract](docs/BUILD.md) · [Validation](validation/VALIDATION.md)

## Quick start

Use Python 3.10 or later. Run these commands from the repository root in Windows PowerShell, Command Prompt or a Unix shell. The Python standard library is sufficient. No downloads, API keys, model server or database are needed.

```sh
python --version
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution predict --input examples/demo.jsonl --output predictions.jsonl
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role support
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role functional
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_08 --assigned-to dev_17
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

Only the last viewer should receive the developer repair. The demo also includes a billing issue, an unclear ticket and a training request. Use their IDs from [demo.jsonl](examples/demo.jsonl) to inspect each route.

## Run a batch

Supply one [ticket object](data/schema/ticket_input.schema.json) per UTF-8 line. To try the supplied practice set, first extract only its inputs. Skip the first command if you already have your own file.

```sh
python -m solution.sample_input
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution view --predictions predictions.jsonl --ticket-id T-20001 --role support
```

The second command replaces the previous predictions file. The practice IDs differ from the demo IDs. Each result carries the original ID, except malformed rows without a usable ID. A processing failure produces a manual-review row. Rerun `index` after changing the history or notes. Do not index practice tickets.

## Evaluate and check

```sh
python -m unittest discover -s tests -v
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

Evaluation reads each input and scores the prediction against its gold labels. The five metrics go into the requested JSON file. The terminal also prints the nearest-rank 95th percentile in seconds, measured per prediction with the local index loaded. This excludes process startup, file I/O and scoring. Costs and language model token counts are zero because the assistant makes no model API calls. Confidence is an evidence score, not a calibrated probability. The practice set is small and was used in development.

The optional `CANDIDATE_NAME` environment variable sets the name in the generated metrics. Set it in the shell before running `evaluate`. See [.env.example](.env.example). The validator checks the report and metrics together. It will flag a blank report template. Follow the [author's report rules](docs/REPORT.md).

## Handling private data

Keep raw predictions, local indexes and incoming tickets private. A prediction contains both public and developer-only fields. Show viewers only the output of `view`. The command assumes a trusted operator supplies the role and assignment. It does not authenticate a person who controls the terminal. Real deployments must restrict file access and obtain identities and assignments from a trusted service.

The supplied historical tickets are synthetic or anonymised assignment data. Do not publish real client tickets or use this public repository to store them.
