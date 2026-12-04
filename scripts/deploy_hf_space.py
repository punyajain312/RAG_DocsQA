"""Deploy the demo to a Hugging Face Space: one container, no other services.

The Space runs the same Dockerfile as everywhere else. Qdrant runs embedded
and in memory inside the API process, and the sample PDFs are indexed at
start-up, so the only outside service is the LLM.

Usage:
    HF_TOKEN=hf_... GROQ_API_KEY=gsk_... python scripts/deploy_hf_space.py [space-name]

HF_TOKEN needs write access (huggingface.co/settings/tokens). The upload key
printed at the end is what POST /ingest requires on the public demo.
"""

import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: RAG DocQA
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Ask questions of PDFs, answered with page citations
---

# RAG DocQA

Document Q&A with page-level citations: FastAPI, Qdrant, two-stage retrieval
(bi-encoder search, then a cross-encoder reranker) and an LLM that answers
only from the retrieved text.

Three sample documents are loaded: an employee handbook, financial procedures
and an IT policy. Ask about them, for example "How many days a week can I work
from home?".

Source, tests and evaluation results: {repo_url}
"""

# What the container needs besides the code. Nothing here is secret.
VARIABLES = {
    "LLM_PROVIDER": "groq",
    "QDRANT_PATH": ":memory:",
    "SEED_SAMPLE_DOCS": "true",
}

SHIPPED = ["app", "data", "frontend/index.html", "requirements.txt", "Dockerfile"]


def build_folder(target: Path, repo_url: str) -> None:
    for name in SHIPPED:
        src, dst = ROOT / name, target / name
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "ui"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    (target / "README.md").write_text(SPACE_README.format(repo_url=repo_url))


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    groq_key = os.environ.get("GROQ_API_KEY")
    if not token or not groq_key:
        sys.exit("Set HF_TOKEN and GROQ_API_KEY first. See the top of this file.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    user = api.whoami()["name"]
    space_name = sys.argv[1] if len(sys.argv) > 1 else "docqa"
    repo_id = f"{user}/{space_name}"
    repo_url = os.environ.get("REPO_URL", "https://github.com/punyajain312/RAG_DocsQA")

    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    # Set the configuration before the code, so the first build starts with it.
    for key, value in VARIABLES.items():
        api.add_space_variable(repo_id, key, value)
    api.add_space_secret(repo_id, "GROQ_API_KEY", groq_key)
    ingest_key = os.environ.get("INGEST_API_KEY") or secrets.token_urlsafe(24)
    api.add_space_secret(repo_id, "INGEST_API_KEY", ingest_key)

    with tempfile.TemporaryDirectory() as tmp:
        build_folder(Path(tmp), repo_url)
        api.upload_folder(
            folder_path=tmp,
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy RAG DocQA",
            delete_patterns=["*"],
        )

    host = repo_id.replace("/", "-").replace("_", "-").lower()
    print(f"Space:   https://huggingface.co/spaces/{repo_id}")
    print(f"Live at: https://{host}.hf.space  (the first build takes about 10 minutes)")
    print(f"Upload key for POST /ingest (X-API-Key header): {ingest_key}")


if __name__ == "__main__":
    main()
