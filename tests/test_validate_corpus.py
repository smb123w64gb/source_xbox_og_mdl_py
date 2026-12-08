"""Corpus validation script for an extracted Half-Life 2 (Original Xbox) models/ directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from source_xbox_og.cli import cmd_validate


def main() -> int:
    default_root = Path(os.environ.get("HL2_XBOX_MODELS", r"D:\XBhl2\Extract\root\models"))
    if not default_root.exists():
        print(f"Models directory not found: {default_root}")
        return 0
    return cmd_validate(default_root)


if __name__ == "__main__":
    sys.exit(main())
