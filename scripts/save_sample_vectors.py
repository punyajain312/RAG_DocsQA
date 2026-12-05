"""Embed the sample PDFs in data/ once and save the vectors next to them.

The Docker image runs this at build time, where CPU is plentiful, so the
server loads the saved vectors at start-up instead of embedding every page
again on a small host. Stale files (other model or chunk settings) are
ignored at start-up, so running it is always optional.

Usage:
    python scripts/save_sample_vectors.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import SAMPLE_DOCS_DIR, save_sample_vectors  # noqa: E402

if __name__ == "__main__":
    count = save_sample_vectors()
    print(f"Saved vectors for {count} PDF(s) in {SAMPLE_DOCS_DIR / '.vectors'}")
