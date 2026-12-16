"""Query-conditioned evidence selectors used inside OPEN and READ."""

from __future__ import annotations

import json
import re

from mmseeker.config import config
from mmseeker.prompts import (
    TEXT_EXTRACTOR_PROMPT,
    VISUAL_EXTRACTOR_PROMPT,
)
from mmseeker.utils.llm import LLMClient


def _one_json_object(raw):
    if not isinstance(raw, str):
        raise ValueError("extractor output must be text")
    decoder = json.JSONDecoder()
    parsed = None
    parsed_end = None
    for index, character in enumerate(raw):
        if character != "{":
            continue
        try:
            value, length = decoder.raw_decode(raw[index:])
        except json.JSONDecodeError:
            continue
        parsed = value
        parsed_end = index + length
        break
    if not isinstance(parsed, dict):
        raise ValueError("extractor must return exactly one JSON object")
    suffix = raw[parsed_end:]
    for index, character in enumerate(suffix):
        if character != "{":
            continue
        try:
            decoder.raw_decode(suffix[index:])
        except json.JSONDecodeError:
            continue
        raise ValueError("extractor must return exactly one JSON object")
    return parsed


def split_clean_text(text, max_characters=None, overlap_paragraphs=None):
    """Split cleaned text on paragraph boundaries while preserving offsets."""
    max_characters = max_characters or config.TEXT_CHUNK_CHARACTERS
    overlap_paragraphs = (
        config.TEXT_CHUNK_OVERLAP_PARAGRAPHS
        if overlap_paragraphs is None
        else max(0, overlap_paragraphs)
    )
    paragraphs = [
        (match.start(), match.end()) for match in re.finditer(r"[^\n]+", text)
    ]
    chunks = []
    index = 0
    while index < len(paragraphs):
        start = paragraphs[index][0]
        last = index
        while last + 1 < len(paragraphs):
            candidate_end = paragraphs[last + 1][1]
            if candidate_end - start > max_characters:
                break
            last += 1
        end = paragraphs[last][1]
        if end - start > max_characters:
            for offset in range(start, end, max_characters):
                chunk_end = min(end, offset + max_characters)
                chunks.append(
                    {
                        "index": len(chunks),
                        "start": offset,
                        "end": chunk_end,
                        "text": text[offset:chunk_end],
                    }
                )
            index += 1
            continue
        chunks.append(
            {
                "index": len(chunks),
                "start": start,
                "end": end,
                "text": text[start:end],
            }
        )
        index = max(index + 1, last + 1 - overlap_paragraphs)
    return chunks


class TextEvidenceExtractor:
    def __init__(self, llm_client=None):
        self.llm = llm_client or LLMClient(
            model_name=config.EXTRACTOR_MODEL_NAME
        )

    @staticmethod
    def _locate_spans(chunk, values):
        located = []
        used = set()
        for value in values:
            if not isinstance(value, str) or not value:
                raise ValueError(
                    "every extracted span must be a non-empty string"
                )
            search_start = 0
            match_start = -1
            while True:
                match_start = chunk["text"].find(value, search_start)
                if match_start < 0:
                    break
                absolute = (
                    chunk["start"] + match_start,
                    chunk["start"] + match_start + len(value),
                )
                if absolute not in used:
                    used.add(absolute)
                    located.append(
                        {
                            "text": value,
                            "start": absolute[0],
                            "end": absolute[1],
                            "batch_index": chunk["index"],
                        }
                    )
                    break
                search_start = match_start + 1
            if match_start < 0:
                raise ValueError(
                    "extractor returned text absent from its source chunk"
                )
        return located

    def extract(self, text, query):
        chunks = split_clean_text(text)
        spans = []
        calls = []
        failed_batches = []
        seen = set()
        for chunk in chunks:
            user_prompt = (
                f"[Information need]\n{query}\n\n"
                f"[Cleaned webpage excerpt]\n{chunk['text']}"
            )
            try:
                raw = self.llm.generate(
                    system_prompt=TEXT_EXTRACTOR_PROMPT,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_tokens=config.EXTRACTOR_MAX_TOKENS,
                )
                payload = _one_json_object(raw)
                if set(payload) != {"spans"} or not isinstance(
                    payload["spans"], list
                ):
                    raise ValueError("text extractor requires one spans list")
                selected = self._locate_spans(chunk, payload["spans"])
                for span in selected:
                    identity = (span["start"], span["end"], span["text"])
                    if identity not in seen:
                        seen.add(identity)
                        spans.append(span)
                calls.append(
                    {
                        "batch_index": chunk["index"],
                        "status": "success",
                        "selected_count": len(selected),
                        "raw_output": raw,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                failed_batches.append(chunk["index"])
                calls.append(
                    {
                        "batch_index": chunk["index"],
                        "status": "error",
                        "error": str(exc),
                    }
                )
        spans.sort(key=lambda item: (item["start"], item["end"]))
        return {
            "spans": spans,
            "calls": calls,
            "batch_count": len(chunks),
            "failed_batches": failed_batches,
            "incomplete": bool(failed_batches),
        }


class VisualEvidenceExtractor:
    def __init__(self, llm_client=None):
        self.llm = llm_client or LLMClient(
            model_name=config.EXTRACTOR_MODEL_NAME
        )

    @staticmethod
    def _validate_regions(payload, allowed_ids, batch_index):
        if set(payload) != {"regions"} or not isinstance(
            payload["regions"], list
        ):
            raise ValueError("visual extractor requires one regions list")
        regions = []
        for item in payload["regions"]:
            if not isinstance(item, dict) or set(item) != {"image_id", "bbox"}:
                raise ValueError("every region requires image_id and bbox")
            image_id = item["image_id"]
            if image_id not in allowed_ids:
                raise ValueError(f"unknown extractor image_id: {image_id!r}")
            bbox = item["bbox"]
            if not isinstance(bbox, dict) or set(bbox) != {
                "x1",
                "y1",
                "x2",
                "y2",
            }:
                raise ValueError("region bbox requires x1, y1, x2, y2")
            try:
                bbox = {key: float(value) for key, value in bbox.items()}
            except (TypeError, ValueError):
                raise ValueError(
                    "region coordinates must be numeric"
                ) from None
            if not all(0.0 <= value <= 1.0 for value in bbox.values()):
                raise ValueError("region coordinates must be in [0, 1]")
            if bbox["x1"] >= bbox["x2"] or bbox["y1"] >= bbox["y2"]:
                raise ValueError("region requires x1 < x2 and y1 < y2")
            regions.append(
                {
                    "image_id": image_id,
                    "bbox": bbox,
                    "batch_index": batch_index,
                }
            )
        return regions

    def extract(self, images, query):
        batch_size = max(1, config.VISUAL_TILES_PER_BATCH)
        regions = []
        calls = []
        failed_batches = []
        for batch_index, start in enumerate(range(0, len(images), batch_size)):
            batch = images[start : start + batch_size]
            allowed_ids = {image["evidence_id"] for image in batch}
            labels = [
                f"Webpage tile (evidence_id={image['evidence_id']})"
                for image in batch
            ]
            try:
                raw = self.llm.generate(
                    system_prompt=VISUAL_EXTRACTOR_PROMPT,
                    user_prompt=f"[Information need]\n{query}",
                    image_paths=[image["path"] for image in batch],
                    image_labels=labels,
                    temperature=0.0,
                    max_tokens=config.EXTRACTOR_MAX_TOKENS,
                )
                selected = self._validate_regions(
                    _one_json_object(raw), allowed_ids, batch_index
                )
                regions.extend(selected)
                calls.append(
                    {
                        "batch_index": batch_index,
                        "status": "success",
                        "selected_count": len(selected),
                        "raw_output": raw,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                failed_batches.append(batch_index)
                calls.append(
                    {
                        "batch_index": batch_index,
                        "status": "error",
                        "error": str(exc),
                    }
                )
        return {
            "regions": regions,
            "calls": calls,
            "batch_count": len(calls),
            "failed_batches": failed_batches,
            "incomplete": bool(failed_batches),
        }


__all__ = [
    "TextEvidenceExtractor",
    "VisualEvidenceExtractor",
    "split_clean_text",
]
