"""Embed the sample PDFs in data/ once and save the vectors next to them,
along with the search results for the example questions.

The Docker image runs this at build time, where CPU is plentiful, so the
server loads the saved work at start-up instead of embedding every page, and
reranking for each example, again on a small host. Anything saved under other
model or retrieval settings is ignored at start-up, so running it is always
optional.

Usage:
    python scripts/save_sample_vectors.py
"""

import os
import sys
from pathlib import Path

# The example searches run against a throwaway in-memory index.
os.environ["QDRANT_PATH"] = ":memory:"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import samples  # noqa: E402
from app.config import settings  # noqa: E402
from app.store.qdrant_store import client_from_settings, ensure_collection  # noqa: E402

if __name__ == "__main__":
    count = samples.save_sample_vectors()
    print(f"Saved vectors for {count} PDF(s) in {samples.SAMPLE_DOCS_DIR / '.vectors'}")
    ensure_collection(client_from_settings(), settings.qdrant_collection, settings.embedding_dim)
    samples.seed_sample_docs()
    print(f"Saved search results for {samples.save_example_retrievals()} example question(s)")
