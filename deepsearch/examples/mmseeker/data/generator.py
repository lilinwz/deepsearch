"""Structured model calls used by the query-generation pipeline."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, TypeVar

from data.config import PipelineConfig, config

ValidatedValue = TypeVar("ValidatedValue")


def parse_json_object(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("model returned an empty response")
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        first_newline = text.find("\n")
        text = text[first_newline + 1 : -3].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        payload = None
        for index, character in enumerate(text):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break
    if not isinstance(payload, dict):
        raise ValueError("model response does not contain a JSON object")
    return payload


class StructuredGenerator:
    def __init__(
        self,
        settings: PipelineConfig = config,
        llm_client: Any | None = None,
    ):
        self.settings = settings
        if llm_client is None:
            from openjiuwen_deepsearch.algorithm.mmseeker.utils.llm import LLMClient

            llm_client = LLMClient(model_name=settings.generator_model)
        self.llm = llm_client

    def generate_json(
        self,
        *,
        system_prompt: str,
        payload: dict[str, Any],
        image_paths: list[str] | None = None,
        image_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        user_prompt = json.dumps(payload, ensure_ascii=False, indent=2)
        for _ in range(self.settings.generator_attempts):
            if last_error is not None:
                user_prompt = (
                    f"{user_prompt}\n\nYour prior output was invalid: {last_error}. "
                    "Return one corrected JSON object only."
                )
            try:
                raw = self.llm.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    image_paths=image_paths,
                    image_labels=image_labels,
                    temperature=0.0,
                    max_tokens=self.settings.generator_max_tokens,
                )
                return parse_json_object(raw)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        raise RuntimeError(
            "structured generation failed after "
            f"{self.settings.generator_attempts} attempts: {last_error}"
        ) from last_error

    def generate_validated_json(
        self,
        *,
        system_prompt: str,
        payload: dict[str, Any],
        validator: Callable[[dict[str, Any]], ValidatedValue],
        image_paths: list[str] | None = None,
        image_labels: list[str] | None = None,
    ) -> ValidatedValue:
        request_payload = payload
        previous_output: dict[str, Any] | None = None
        last_error: ValueError | None = None
        for validation_attempt in range(
            1, self.settings.generator_attempts + 1
        ):
            candidate = self.generate_json(
                system_prompt=system_prompt,
                payload=request_payload,
                image_paths=image_paths,
                image_labels=image_labels,
            )
            try:
                return validator(candidate)
            except ValueError as exc:
                previous_output = candidate
                last_error = exc
                request_payload = {
                    **payload,
                    "_validation_repair": {
                        "attempt": validation_attempt,
                        "error": str(exc),
                        "previous_output": previous_output,
                        "instruction": (
                            "Correct only the schema or references identified by "
                            "the error. Return the complete corrected JSON object."
                        ),
                    },
                }
        serialized_output = json.dumps(
            previous_output, ensure_ascii=False, separators=(",", ":")
        )
        raise ValueError(
            "model output failed validation after "
            f"{self.settings.generator_attempts} attempts: {last_error}; "
            f"last_output={serialized_output}"
        ) from last_error
