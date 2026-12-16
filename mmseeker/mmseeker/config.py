"""MMSeeker runtime configuration."""

from __future__ import annotations

import os
import re
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # Queue workers do not otherwise require python-dotenv.

    def load_dotenv(*args, **kwargs):
        return False


ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


def _as_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_list(name: str) -> tuple[str, ...]:
    value = os.getenv(name, "")
    return tuple(item for item in re.split(r"[\s,;]+", value.strip()) if item)


class Config:
    # Model
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", os.getenv("API_KEY", ""))
    OPENAI_BASE_URL = os.getenv(
        "OPENAI_BASE_URL",
        os.getenv("BASE_URL", "https://api.openai.com/v1"),
    )
    MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3-VL-30B-A3B-Instruct")
    MODEL_REQUEST_TIMEOUT_SECONDS = float(
        os.getenv("MODEL_REQUEST_TIMEOUT_SECONDS", "1800")
    )
    MODEL_RETRIES = int(os.getenv("MODEL_RETRIES", "3"))
    MODEL_RETRY_BACKOFF_SECONDS = float(
        os.getenv("MODEL_RETRY_BACKOFF_SECONDS", "30")
    )
    MAX_GENERATION_TOKENS = int(os.getenv("MAX_GENERATION_TOKENS", "16384"))

    # Search
    SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")
    SERPER_API_KEYS = _as_list("SERPER_API_KEYS") or (
        (SERPER_API_KEY,) if SERPER_API_KEY else ()
    )
    SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
    SEARCH_TIMEOUT_SECONDS = float(os.getenv("SEARCH_TIMEOUT_SECONDS", "10"))
    SEARCH_RETRIES = int(os.getenv("SEARCH_RETRIES", "1"))
    SEARCH_CACHE_TTL_SECONDS = float(
        os.getenv("SEARCH_CACHE_TTL_SECONDS", str(7 * 24 * 60 * 60))
    )

    # Agent turn budget and history
    MAX_STEPS = int(os.getenv("MAX_STEPS", "30"))
    MAX_CONSECUTIVE_INVALID_ACTIONS = int(
        os.getenv("MAX_CONSECUTIVE_INVALID_ACTIONS", "3")
    )
    MAX_CONSECUTIVE_PAGE_FAILURES = int(
        os.getenv("MAX_CONSECUTIVE_PAGE_FAILURES", "2")
    )
    REQUIRE_RETRIEVAL_BEFORE_FINISH = _as_bool(
        "REQUIRE_RETRIEVAL_BEFORE_FINISH", True
    )
    TRAJECTORY_TIMEOUT_SECONDS = float(
        os.getenv("TRAJECTORY_TIMEOUT_SECONDS", "7200")
    )
    MODEL_HISTORY_TEXT_LIMIT = int(
        os.getenv("MODEL_HISTORY_TEXT_LIMIT", "2000")
    )
    MODEL_HISTORY_RESULT_ITEMS = int(
        os.getenv("MODEL_HISTORY_RESULT_ITEMS", "10")
    )
    MODEL_HISTORY_RECENT_STEPS = int(
        os.getenv("MODEL_HISTORY_RECENT_STEPS", "6")
    )
    NOTE_MAX_COUNT = int(os.getenv("NOTE_MAX_COUNT", "12"))
    NOTE_MAX_CHARACTERS = int(os.getenv("NOTE_MAX_CHARACTERS", "600"))
    NOTE_TOTAL_CHARACTERS = int(os.getenv("NOTE_TOTAL_CHARACTERS", "4000"))

    # Filesystem
    CACHE_DIR = os.getenv("CACHE_DIR") or str(
        Path.home() / ".cache" / "mmseeker"
    )
    SAVE_TRAJECTORY = _as_bool("SAVE_TRAJECTORY", True)
    SEARCH_CACHE_DIR = os.path.join(CACHE_DIR, "search")
    SCREENSHOT_CACHE_DIR = os.path.join(CACHE_DIR, "screenshots")
    USER_IMAGE_CACHE_DIR = os.path.join(CACHE_DIR, "user_images")
    CROP_CACHE_DIR = os.path.join(CACHE_DIR, "crops")
    TRAJECTORY_DIR = os.path.join(CACHE_DIR, "trajectories")

    # Browser and image handling
    VIEWPORT_WIDTH = int(os.getenv("VIEWPORT_WIDTH", "1600"))
    VIEWPORT_HEIGHT = int(os.getenv("VIEWPORT_HEIGHT", "2000"))
    DEVICE_SCALE_FACTOR = float(os.getenv("DEVICE_SCALE_FACTOR", "1"))
    USER_AGENT = os.getenv(
        "USER_AGENT",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    )
    LOCALE = os.getenv("LOCALE", "en-US")
    TIMEZONE_ID = os.getenv("TIMEZONE_ID", "UTC")
    PAGE_LOAD_TIMEOUT_SECONDS = float(
        os.getenv("PAGE_LOAD_TIMEOUT_SECONDS", "20")
    )
    POST_LOAD_WAIT_SECONDS = float(os.getenv("POST_LOAD_WAIT_SECONDS", "3"))
    PAGE_ZOOM = os.getenv("PAGE_ZOOM", "1")
    MAX_PAGE_STAY_SECONDS = float(os.getenv("MAX_PAGE_STAY_SECONDS", "180"))
    MAX_REDIRECTS = int(os.getenv("MAX_REDIRECTS", "10"))
    DISMISS_OVERLAYS = _as_bool("DISMISS_OVERLAYS", True)
    FULL_PAGE_TILE_HEIGHT = int(os.getenv("FULL_PAGE_TILE_HEIGHT", "2400"))
    FULL_PAGE_TILE_OVERLAP = int(os.getenv("FULL_PAGE_TILE_OVERLAP", "240"))
    MAX_FULL_PAGE_TILES = int(os.getenv("MAX_FULL_PAGE_TILES", "16"))
    FULL_PAGE_LAZY_LOAD_MAX_STEPS = int(
        os.getenv("FULL_PAGE_LAZY_LOAD_MAX_STEPS", "32")
    )
    LAZY_LOAD_VIEWPORT_RATIO = float(
        os.getenv("LAZY_LOAD_VIEWPORT_RATIO", "0.8")
    )
    LAZY_LOAD_WAIT_SECONDS = float(os.getenv("LAZY_LOAD_WAIT_SECONDS", "0.2"))
    MAX_USER_IMAGE_BYTES = int(
        os.getenv("MAX_USER_IMAGE_BYTES", str(50 * 1024 * 1024))
    )
    MAX_USER_IMAGES = int(os.getenv("MAX_USER_IMAGES", "8"))
    MIN_MODEL_IMAGE_SIDE_PIXELS = int(
        os.getenv("MIN_MODEL_IMAGE_SIDE_PIXELS", "28")
    )
    MIN_CROP_WIDTH = float(os.getenv("MIN_CROP_WIDTH", "0.02"))
    MIN_CROP_HEIGHT = float(os.getenv("MIN_CROP_HEIGHT", "0.02"))
    MIN_CROP_AREA = float(os.getenv("MIN_CROP_AREA", "0.001"))
    DUPLICATE_CROP_IOU_THRESHOLD = float(
        os.getenv("DUPLICATE_CROP_IOU_THRESHOLD", "0.9")
    )

    # Crop publishing
    CROP_PUBLIC_BASE_URL = os.getenv("CROP_PUBLIC_BASE_URL", "").rstrip("/")
    CROP_PUBLISHER = os.getenv("CROP_PUBLISHER", "").strip().lower()
    CROP_GITHUB_TOKEN = os.getenv("CROP_GITHUB_TOKEN", "")
    CROP_GITHUB_REPOSITORY = os.getenv("CROP_GITHUB_REPOSITORY", "")
    CROP_GITHUB_BRANCH = os.getenv("CROP_GITHUB_BRANCH", "main")
    CROP_GITHUB_PATH_PREFIX = os.getenv(
        "CROP_GITHUB_PATH_PREFIX", "mmseeker-crops"
    )
    CROP_GITHUB_API_URL = os.getenv(
        "CROP_GITHUB_API_URL", "https://api.github.com"
    )

    @property
    def browser_fingerprint(self) -> dict:
        return {
            "viewport": [self.VIEWPORT_WIDTH, self.VIEWPORT_HEIGHT],
            "full_page_tile_height": self.FULL_PAGE_TILE_HEIGHT,
            "full_page_tile_overlap": self.FULL_PAGE_TILE_OVERLAP,
            "max_full_page_tiles": self.MAX_FULL_PAGE_TILES,
            "full_page_lazy_load_max_steps": self.FULL_PAGE_LAZY_LOAD_MAX_STEPS,
            "device_scale_factor": self.DEVICE_SCALE_FACTOR,
            "zoom": self.PAGE_ZOOM,
            "user_agent": self.USER_AGENT,
            "locale": self.LOCALE,
            "timezone": self.TIMEZONE_ID,
        }


base_config = Config()

for directory in (
    base_config.CACHE_DIR,
    base_config.SEARCH_CACHE_DIR,
    base_config.SCREENSHOT_CACHE_DIR,
    base_config.USER_IMAGE_CACHE_DIR,
    base_config.CROP_CACHE_DIR,
    base_config.TRAJECTORY_DIR,
):
    os.makedirs(directory, mode=0o700, exist_ok=True)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


class MMSeekerConfig:
    VERSION = "mmseeker"
    ROOT_DIR = Path(__file__).resolve().parents[1]

    CACHE_DIR = base_config.CACHE_DIR
    TRAJECTORY_DIR = os.path.join(CACHE_DIR, "trajectories")
    PAGE_TEXT_DIR = os.path.join(CACHE_DIR, "page_text")

    EXTRACTOR_MODEL_NAME = base_config.MODEL_NAME
    EXTRACTOR_MAX_TOKENS = int(_env("MMSEEKER_EXTRACTOR_MAX_TOKENS", "16384"))
    TEXT_CHUNK_CHARACTERS = int(
        _env("MMSEEKER_TEXT_CHUNK_CHARACTERS", "24000")
    )
    TEXT_CHUNK_OVERLAP_PARAGRAPHS = int(
        _env("MMSEEKER_TEXT_CHUNK_OVERLAP_PARAGRAPHS", "1")
    )
    VISUAL_TILES_PER_BATCH = int(_env("MMSEEKER_VISUAL_TILES_PER_BATCH", "8"))
    MAX_FULL_PAGE_TILES = None

    def __getattr__(self, name: str):
        return getattr(base_config, name)

    @property
    def browser_fingerprint(self) -> dict:
        fingerprint = dict(base_config.browser_fingerprint)
        fingerprint.update(
            {
                "runtime_version": self.VERSION,
                "full_page_tile_limit": None,
                "visual_tiles_per_batch": self.VISUAL_TILES_PER_BATCH,
            }
        )
        return fingerprint


config = MMSeekerConfig()

for directory in (
    config.CACHE_DIR,
    config.TRAJECTORY_DIR,
    config.PAGE_TEXT_DIR,
):
    os.makedirs(directory, mode=0o700, exist_ok=True)
