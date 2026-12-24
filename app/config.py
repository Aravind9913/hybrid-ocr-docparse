"""Application configuration loaded from .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for DocParse pipeline, DB, and AI providers."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/my_docparse"

    # Groq (OpenAI-compatible)
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_TEXT_MODEL: str = "openai/gpt-oss-120b"
    GROQ_VISION_MODEL: str = "meta-llama/llama-4-scout-17b-16e-instruct"

    # AWS Textract (optional Tier 3)
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_REGION: str = "us-east-1"

    # Multilingual Embeddings
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-small"
    EMBEDDING_DIM: int = 384

    # OCR Pipeline
    ACCURACY_THRESHOLD: float = 90.0
    MIN_ACCEPT_QUALITY: float = 50.0
    TESSERACT_CMD: str = ""
    TESSDATA_BEST_DIR: str = ""
    PDF_RENDER_DPI: int = 250
    PDF_RETRY_DPI: int = 350

    # Local TrOCR Handwritten Cursive Rescue & PaddleOCR-VL-1.8 (GOT-OCR 2.0 disabled)
    ENABLE_TROCR_HANDWRITING: bool = True
    TROCR_MODEL: str = "microsoft/trocr-base-handwritten"  # Supports "base" or "large" (trocr-large-handwritten)
    TROCR_USE_FP16: bool = True
    TROCR_BATCH_SIZE: int = 4
    TROCR_NUM_BEAMS: int = 2
    ENABLE_PADDLEOCR_VL: bool = True
    PADDLEOCR_VL_MODEL: str = "PaddlePaddle/PaddleOCR-VL-1.8"
    PADDLEOCR_VL_MAX_PIXELS: int = 28 * 28 * 896
    PADDLEOCR_VL_MAX_NEW_TOKENS: int = 512
    PADDLEOCR_VL_PREFERRED: bool = True  # Upgrade non-native scans below 95% with PaddleOCR-VL-1.8
    ENABLE_GOT_OCR: bool = False  # Removed from active waterfall; replaced by PaddleOCR-VL-1.8
    GOT_OCR_MODEL: str = "stepfun-ai/GOT-OCR-2.0-hf"
    GOT_OCR_MAX_TOKENS: int = 1500
    ENABLE_MASKED_LM_CORRECTION: bool = False  # Optional CPU MaskedLM candidate re-ranker
    MASKED_LM_MODEL: str = "distilbert-base-uncased"
    CLASSIFY_HANDWRITTEN_AFTER_PAGES: int = 3  # Skip Tesseract + 350 DPI retry after N handwritten pages

    # Minimal-AI & Performance Controls
    ENABLE_AI_VISION: bool = True
    SUMMARY_PROVIDER: str = "local"  # "local" (0 API calls), "auto", or "groq"
    ENABLE_LOCAL_LLM_SUMMARY: bool = True
    LOCAL_SUMMARY_MODEL: str = "sshleifer/distilbart-cnn-12-6"
    LOCAL_SUMMARY_MAX_TOKENS: int = 200
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_SUMMARY_MODEL: str = ""
    AI_SUMMARY_MODE: str = "minimal"  # "minimal" (single digest) or "full" (map-reduce)
    AI_CHAT_CACHE_THRESHOLD: float = 0.94  # Reuse cached answer from pgvector chat history when >= threshold
    AI_VISION_MAX_DIM: int = 1600  # JPEG resize cap so Groq never returns 413 Payload Too Large
    AI_BUDGET_PAGE_PCT: float = 1.0  # 1.0 = no artificial page cap; set e.g. 0.05 in .env to cap fallback
    OCR_CACHE_ENABLED: bool = True
    OCR_PARALLEL_WORKERS: int = 0  # 0 = sequential; >0 uses ProcessPoolExecutor (or -1 for cpu_count - 1)

    # Storage paths
    UPLOAD_DIR: Path = BASE_DIR / "storage" / "uploads"
    TEMP_PAGES_DIR: Path = BASE_DIR / "storage" / "temp_pages"
    LOGS_DIR: Path = BASE_DIR / "storage" / "logs"
    OCR_CACHE_DIR: Path = BASE_DIR / "storage" / "cache"
    REFERENCE_TEXTS_DIR: Path = BASE_DIR / "reference_texts"
    GOLD_TEXTS_DIR: Path = BASE_DIR / "gold"

    @property
    def resolved_trocr_model(self) -> str:
        name = (self.TROCR_MODEL or "microsoft/trocr-base-handwritten").strip()
        aliases = {
            "base": "microsoft/trocr-base-handwritten",
            "trocr-base-handwritten": "microsoft/trocr-base-handwritten",
            "large": "microsoft/trocr-large-handwritten",
            "large-handwritten": "microsoft/trocr-large-handwritten",
            "trocr-large-handwritten": "microsoft/trocr-large-handwritten",
        }
        return aliases.get(name.lower(), name)

    @property
    def has_aws_credentials(self) -> bool:
        return bool(self.AWS_ACCESS_KEY_ID.strip() and self.AWS_SECRET_ACCESS_KEY.strip())

    @property
    def has_groq_key(self) -> bool:
        return bool(self.GROQ_API_KEY.strip())

    def ensure_dirs(self) -> None:
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.TEMP_PAGES_DIR.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
