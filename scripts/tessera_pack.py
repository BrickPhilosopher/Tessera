#!/usr/bin/env python3
"""CLI entrypoint for tessera-pack (Static Tessera Knowledge Library)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chroma_cipher.tessera_pack import main

if __name__ == "__main__":
    raise SystemExit(main())
