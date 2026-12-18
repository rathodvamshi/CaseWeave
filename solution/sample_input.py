"""Make an input-only JSONL file to exercise the predict command."""
import json
from pathlib import Path

from .files import output_file


def main():
    rows = json.loads(Path("data/tickets/practice_tickets.json").read_text(encoding="utf-8"))
    path = Path("my_tickets.jsonl")
    if path.exists():
        raise SystemExit(f"{path} already exists. Move it first to keep your input safe.")
    with output_file(path) as out:
        for row in rows:
            out.write(json.dumps(row["input"]) + "\n")
    print(f"Wrote {len(rows)} inputs to {path}")


if __name__ == "__main__":
    main()
