"""Central configuration for the RAG app."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent

# Source corpus
DRIVE_ROOT = Path(r"G:\My Drive")
EXCLUDED_DIR_NAMES = {"999_Private"}

# Google API
GOOGLE_CLIENT_SECRET_PATH = PROJECT_ROOT / "credentials" / "client_secret.json"
GOOGLE_TOKEN_PATH = PROJECT_ROOT / "credentials" / "token.json"
GOOGLE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Storage
DATA_DIR = PROJECT_ROOT / "data"
SQLITE_DB_PATH = DATA_DIR / "index.sqlite"
BM25_INDEX_PATH = DATA_DIR / "bm25_index.pkl"
INGESTION_STATE_PATH = DATA_DIR / "ingestion_state.json"

# Embeddings (local, via Ollama)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIM = 768  # nomic-embed-text output dimension

# Chunking
CHUNK_SIZE_CHARS = 3000
CHUNK_OVERLAP_CHARS = 500

# Retrieval
HYBRID_CANDIDATES_PER_METHOD = 20
RERANK_CANDIDATE_COUNT = 15
FINAL_TOP_K = 6

# Generation
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
GENERATION_MODEL = os.environ.get("GENERATION_MODEL", "claude-sonnet-5")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "claude-sonnet-5")

# File types handled by local extractors (path suffix -> kind)
LOCAL_EXTENSIONS = {".pdf", ".xlsx", ".xls", ".md", ".txt", ".csv"}
# Google Workspace stub files that require the Drive/Docs/Sheets API
GOOGLE_STUB_EXTENSIONS = {".gdoc", ".gsheet", ".gslides"}
