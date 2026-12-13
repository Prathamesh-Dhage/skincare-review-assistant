"""Central configuration and file paths for the Skincare Review Assistant."""

from pathlib import Path
import os
from dotenv import load_dotenv

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

# Load variables from .env into environment variables
load_dotenv(BASE_DIR / ".env")

# Gemini API settings (verified from https://ai.google.dev/gemini-api/docs/models)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

# Optional n8n webhook endpoint
N8N_WEBHOOK_URL: str = os.getenv("N8N_WEBHOOK_URL", "").strip()

# Data file paths
DATA_DIR = BASE_DIR / "data"
RAW_REVIEWS_PATH = DATA_DIR / "raw_reviews.csv"
CLEANED_REVIEWS_PATH = DATA_DIR / "cleaned_reviews.csv"
TAGGED_REVIEWS_PATH = DATA_DIR / "tagged_reviews.csv"
ANALYZED_REVIEWS_PATH = DATA_DIR / "analyzed_reviews.csv"
EVAL_TEMPLATE_PATH = DATA_DIR / "eval_50_template.csv"
EVAL_LABELED_PATH = DATA_DIR / "eval_50_labeled.csv"
