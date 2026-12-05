"""Central configuration. Every setting comes from the environment or .env.

Field names map to environment variables case-insensitively, so
`groq_api_key` is read from GROQ_API_KEY.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM provider: "anthropic" | "groq" | "ollama"
    llm_provider: str = "anthropic"

    # Anthropic
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # Groq (free tier, key from console.groq.com)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    # How hard a reasoning model (gpt-oss) thinks before it answers. Low was
    # measured at about 30% faster and half the tokens, with the same answers
    # on these documents. Empty leaves the model's default.
    groq_reasoning_effort: str = "low"

    # Ollama (fully local, no API key)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    # For models that can "think" before answering (qwen3, deepseek-r1):
    # "true" or "false" turns that on or off. Empty leaves the model's default.
    ollama_think: str = ""

    # Qdrant: set QDRANT_URL for a hosted cluster, otherwise host and port
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "docqa"
    # Embedded Qdrant, with no server: ":memory:" or a directory to keep the
    # index in. When set it wins over the host, port and URL above. It runs
    # inside this process, so it suits one small instance, tests and CI.
    qdrant_path: str = ""

    # Embedding model
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Reranker
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-12-v2-int8"
    use_reranker: bool = True

    # Model runtime (ONNX, through fastembed). On a small server, memory is
    # the limit: each batch of 500-token passages holds its activations in
    # memory at once, so small batches keep the peak low at little cost.
    # model_threads 0 lets ONNX Runtime use every core.
    model_threads: int = 0
    # Load both models at start-up instead of on first use: the first
    # question is faster, and a server without the memory for them fails
    # its deployment instead of a visitor's question. The Docker image
    # turns this on; tests leave it off.
    preload_models: bool = False
    embed_batch_size: int = 8
    rerank_batch_size: int = 4

    # Retrieval
    # 15 candidates keep the same measured quality as 20 (Hit@1 0.94, Hit@5
    # 1.00 on the hard questions) and rerank about a quarter faster; at 10 a
    # hard question is lost. See "Speed" in the README.
    retrieval_top_k: int = 15
    rerank_top_n: int = 5

    # Chunking
    chunk_tokens: int = 500
    chunk_overlap: int = 50

    # Ingestion limits. A PDF larger than this is refused before it is parsed.
    max_upload_mb: int = 20
    # When set, POST /ingest requires this value in the X-API-Key header, so a
    # public deployment cannot be filled with other people's documents.
    ingest_api_key: str = ""
    # Index the PDFs in data/ at start-up when the collection is empty. Meant
    # for a demo running on embedded in-memory Qdrant, which starts empty.
    seed_sample_docs: bool = False

    log_level: str = "INFO"


settings = Settings()
