
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / os.getenv("DATA_DIRECTORY", "data")
CHROMA_DIR = BASE_DIR / os.getenv(
    "CHROMA_PERSIST_DIRECTORY", "chroma_db"
)
TRACE_DIR = BASE_DIR / os.getenv("TRACE_DIRECTORY", "traces")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

TOP_K = int(os.getenv("TOP_K", "5"))


def validate_config():
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing in .env")

    return True


for directory in [DATA_DIR, CHROMA_DIR, TRACE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
