"""Configuration for multimodal query generation.

Every value can be overridden with the environment variable shown beside it.
Model endpoint credentials continue to use the project-level OPENAI_* settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parent
load_dotenv(DATA_DIR.parent / ".env")


@dataclass(frozen=True)
class PipelineConfig:
    # Uses the same OpenAI-compatible model as MMSeeker.
    generator_model: str = os.getenv(
        "MODEL_NAME", "Qwen/Qwen3-VL-30B-A3B-Instruct"
    )
    # Maximum output length and retry count for each structured model call.
    generator_max_tokens: int = int(
        os.getenv("DATA_GENERATOR_MAX_TOKENS", "16384")
    )
    generator_attempts: int = int(os.getenv("DATA_GENERATOR_ATTEMPTS", "3"))

    # Maximum entity replacements per query; 0 chooses a graph-dependent limit.
    max_rewrite_iterations: int = int(os.getenv("DATA_MAX_REWRITES", "0"))
    # Makes rewrite-budget and route sampling reproducible for each ID.
    random_seed: int = int(os.getenv("DATA_RANDOM_SEED", "42"))

    # Retrieval breadth and the maximum visual material sent to the model.
    max_search_results: int = int(os.getenv("DATA_SEARCH_TOP_K", "5"))
    max_candidate_images: int = int(
        os.getenv("DATA_MAX_CANDIDATE_IMAGES", "4")
    )
    max_visual_tiles: int = int(os.getenv("DATA_MAX_VISUAL_TILES", "8"))

    # Fraction of IDs routed through webpage-image/crop acquisition.
    image_web_crop_fraction: float = float(
        os.getenv("DATA_IMAGE_WEB_CROP_FRACTION", "0.2")
    )
    # Safety limits for downloading candidate evidence.
    max_image_bytes: int = int(
        os.getenv("DATA_MAX_IMAGE_BYTES", str(20 * 1024 * 1024))
    )
    download_timeout_seconds: float = float(
        os.getenv("DATA_DOWNLOAD_TIMEOUT_SECONDS", "20")
    )
    # Parent directory for generated JSONL and downloaded/cropped assets.
    output_root: Path = Path(
        os.getenv(
            "DATA_OUTPUT_ROOT",
            str(DATA_DIR / "output"),
        )
    )

    def validate(self) -> None:
        positive_values = {
            "generator_max_tokens": self.generator_max_tokens,
            "generator_attempts": self.generator_attempts,
            "max_search_results": self.max_search_results,
            "max_candidate_images": self.max_candidate_images,
            "max_visual_tiles": self.max_visual_tiles,
            "max_image_bytes": self.max_image_bytes,
            "download_timeout_seconds": self.download_timeout_seconds,
        }
        invalid = [
            name for name, value in positive_values.items() if value <= 0
        ]
        if invalid:
            raise ValueError(
                f"configuration values must be positive: {invalid}"
            )
        if self.max_rewrite_iterations < 0:
            raise ValueError("max_rewrite_iterations must be non-negative")
        if not 0 <= self.image_web_crop_fraction <= 1:
            raise ValueError("image_web_crop_fraction must be in [0, 1]")


config = PipelineConfig()
