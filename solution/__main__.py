"""Four CLI commands, runnable with Python 3.10+ and no third-party packages."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter_ns

from .assistant import predict, view
from .evaluation import evaluate
from .search import Search, build_index
from .files import output_file


def batch(source: Path, target: Path, search: Search):
    if source.resolve() == target.resolve():
        raise ValueError("Use different input and output files.")
    with source.open(encoding="utf-8-sig") as lines, output_file(target) as out:
        for n, line in enumerate(lines, 1):
            start = perf_counter_ns()
            try:
                ticket = json.loads(line)
            except (ValueError, RecursionError):
                print(f"Line {n}: invalid input, sent for manual review.", file=sys.stderr)
                ticket = {"ticket_id": f"invalid-line-{n}"}
            result = predict(ticket, search, start)
            out.write(json.dumps(result, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(prog="python -m solution", allow_abbrev=False)
    commands = parser.add_subparsers(dest="cmd", required=True)
    index = commands.add_parser("index")
    index.add_argument("--tickets", type=Path, required=True)
    run = commands.add_parser("predict")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("--gold", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    show = commands.add_parser("view", allow_abbrev=False)
    show.add_argument("--predictions", type=Path, required=True)
    show.add_argument("--ticket-id", required=True)
    show.add_argument("--role", choices=("client", "support", "functional", "developer"), required=True)
    show.add_argument("--user")
    show.add_argument("--assigned-to")
    args = parser.parse_args()
    try:
        if args.cmd == "index":
            docs = build_index(args.tickets)
            print(f"Indexed {len(docs)} passages from {len({doc.id for doc in docs})} sources.")
        elif args.cmd == "predict":
            batch(args.input, args.output, Search.load())
        elif args.cmd == "evaluate":
            if args.gold.resolve() == args.out.resolve():
                raise ValueError("The metrics file cannot replace the gold dataset.")
            rows = json.loads(args.gold.read_text(encoding="utf-8-sig"))
            name = os.getenv("CANDIDATE_NAME", "").strip() or "Rathod-CaseWeave"
            results, latency = evaluate(rows, Search.load(), args.gold, name)
            with output_file(args.out) as out:
                json.dump(results, out, indent=2, allow_nan=False)
                out.write("\n")
            print(json.dumps(results["metrics"], indent=2))
            print(f"p95_latency_seconds={latency:.9f} (nearest rank, index loaded)")
        else:
            with args.predictions.open(encoding="utf-8-sig") as lines:
                for line in lines:
                    record = json.loads(line)
                    if record["ticket_id"] == args.ticket_id:
                        print(json.dumps(view(record, args.role, args.user, args.assigned_to), indent=2))
                        return
            parser.error("Ticket not found.")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
