"""Pydantic request/response schemas for the API."""


from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    document_id: str
    chunks_indexed: int
    filename: str


class Citation(BaseModel):
    source: str
    page: int
    chunk_id: str
    # The first 200 characters, for a one-line preview.
    text_snippet: str
    # The whole passage the model was shown, so a client can point to the
    # sentence that supports the answer.
    text: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=100)


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_count: int
    reranked_count: int


class DocumentInfo(BaseModel):
    filename: str
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo]
    # False when POST /ingest needs a key, as on a public demo. The web page
    # uses it to hide the upload box instead of letting every upload fail.
    uploads_open: bool
    # False for the first moments after a start, while the documents load.
    ready: bool


class HealthResponse(BaseModel):
    status: str
    qdrant: str
    llm_provider: str
    # False while the models and sample documents are still loading.
    ready: bool


class ChunkMetadata(BaseModel):
    source_filename: str
    page_number: int
    chunk_id: str
    text: str
