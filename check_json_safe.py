# check_json_safe.py
"""
Validate JSON files inside the project, but skip virtualenv and other vendor folders.
Usage: python check_json_safe.py
"""

import json
from pathlib import Path
import sys

ROOT = Path.cwd()  # change if you want a different folder
SKIP_DIR_NAMES = {"venv", ".venv", ".git", "node_modules", "__pycache__"}

def should_skip(path: Path) -> bool:
    # skip if any parent folder is in SKIP_DIR_NAMES
    return any(part in SKIP_DIR_NAMES for part in path.parts)

def validate_json_file(path: Path):
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return "EMPTY"
    try:
        json.loads(text)
        return None
    except json.JSONDecodeError as e:
        return f"JSONDecodeError: {e}"

def main():
    errors = []
    for p in sorted(ROOT.rglob("*.json")):
        if should_skip(p):
            continue
        err = validate_json_file(p)
        if err:
            errors.append((str(p), err))

    if not errors:
        print("✅ All project JSON files parsed OK")
        return 0

    print("❌ JSON problems found:")
    for fname, err in errors:
        print(f" - {fname}  =>  {err}")
    return 2

if __name__ == "__main__":
    sys.exit(main())
