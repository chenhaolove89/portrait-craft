"""Local experiment storage and dataset identity."""

import hashlib
import json
import re
from pathlib import Path


def private_dir(kind: str, name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Choose a simple dataset or run name using letters, digits, '-' or '_'")
    for root in (Path.cwd(), *Path.cwd().parents):
        if (root / ".git").exists():
            path = (root / ".skin-model" / kind / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Private output must stay inside this worktree")
            return path
    raise ValueError("Run from inside the portrait-craft worktree")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
