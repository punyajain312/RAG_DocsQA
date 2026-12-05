"""Check a running container the way a visitor would use the public demo.

CI starts the image with the limits of a free host (512 MB, a tenth of a CPU)
and runs this against it. Standard library only, so it runs anywhere.

Usage:
    BASE_URL=http://localhost:8000 HAS_LLM=true python scripts/container_check.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("BASE_URL", "http://localhost:8000").rstrip("/")
HAS_LLM = os.environ.get("HAS_LLM", "").lower() == "true"


def call(method: str, path: str, payload: dict | None = None, raw: bytes | None = None, ctype: str = ""):
    data = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", ctype or "application/json")
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=180) as res:
            body = res.read()
            status = res.status
    except urllib.error.HTTPError as err:
        body, status = err.read(), err.code
    elapsed = time.monotonic() - started
    try:
        return status, json.loads(body), elapsed
    except ValueError:
        return status, body.decode(errors="replace"), elapsed


failures: list[str] = []


def check(ok: bool, label: str) -> None:
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


status, page, _ = call("GET", "/")
check(status == 200 and "<html" in str(page).lower(), "the web page is served at /")

status, health, _ = call("GET", "/api/health")
check(status == 200 and health.get("qdrant") == "ok", f"health is ok: {health}")

status, docs, _ = call("GET", "/api/documents")
names = [d["filename"] for d in docs.get("documents", [])] if status == 200 else []
check(len(names) == 3, f"the three sample documents are indexed: {names}")
check(docs.get("uploads_open") is False, "uploads are closed when INGEST_API_KEY is set")

boundary = "----check"
upload = (
    f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.pdf\"\r\n"
    f"Content-Type: application/pdf\r\n\r\n%PDF-1.4\r\n--{boundary}--\r\n"
).encode()
status, _, _ = call("POST", "/api/ingest", raw=upload, ctype=f"multipart/form-data; boundary={boundary}")
check(status == 401, f"an upload without the key is refused ({status})")

questions = [
    ("How many days a week can I work from home?", "employee_handbook.pdf", 15),
    ("Who signs off on buying a $60,000 machine?", "financial_procedures.pdf", 7),
]
for question, source, page_number in questions:
    status, body, seconds = call("POST", "/api/query", {"question": question})
    if HAS_LLM:
        cited = [(c["source"], c["page"]) for c in body.get("citations", [])] if status == 200 else []
        check(status == 200 and (source, page_number) in cited, f"{question!r} cites {source} p{page_number} ({status}, {seconds:.1f}s)")
        if status == 200:
            print("     answer:", body["answer"][:160].replace("\n", " "))
    else:
        # No LLM reachable: retrieval and reranking run, then the LLM call
        # fails and is reported as 502. This still loads every model.
        check(status == 502, f"{question!r} runs retrieval, then reports the unreachable LLM ({status}, {seconds:.1f}s)")

if HAS_LLM:
    status, body, seconds = call("POST", "/api/query", {"question": "What is the capital of France?"})
    ok = status == 200 and body.get("citations") == []
    check(ok, f"an unrelated question is refused without sources ({status}, {seconds:.1f}s)")
    if not ok:
        print("     response:", str(body)[:300])

print()
print(f"{len(failures)} check(s) failed" if failures else "all checks passed")
sys.exit(1 if failures else 0)
