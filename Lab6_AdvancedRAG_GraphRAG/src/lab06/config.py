"""Edit defaults here; matching environment variables take precedence."""
import os

LLM_PROVIDER = "ollama"  # ollama or vertex
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3:4b"
OLLAMA_EMBED_MODEL = "nomic-embed-text"
VERTEX_PROJECT_ID = ""
VERTEX_LOCATION = "us-central1"
VERTEX_MODEL = ""
VERTEX_EMBED_MODEL = "gemini-embedding-001"

CHUNK_SIZE = 420
CHUNK_OVERLAP = 60
MAX_PAGES_PER_PDF = 3
MAX_CHUNKS = 240
MAX_CHUNKS_PER_SOURCE = 10
TOP_K = 4
MAX_GRAPH_CHUNKS = 40
RRF_K = 60
PDF_OCR_ENABLED = True
OCR_MIN_CHARS = 60
OCR_DPI = 200
OCR_LANGUAGE = "eng"


def setting(name):
    value = os.environ.get(name, globals()[name]).strip()
    if not value:
        raise ValueError(f"Configure {name} in src/lab06/config.py or the environment")
    return value


def provider_name():
    name = setting("LLM_PROVIDER").lower()
    if name not in {"ollama", "vertex"}:
        raise ValueError('LLM_PROVIDER must be "ollama" or "vertex"')
    return name
