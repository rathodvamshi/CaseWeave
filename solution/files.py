"""Safe writes for private local files."""
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def output_file(path: Path):
    """Publish complete outputs atomically. mkstemp limits POSIX access to the owner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            yield stream
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
