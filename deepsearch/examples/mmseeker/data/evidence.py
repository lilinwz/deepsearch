"""Grounded web-evidence acquisition built from MMSeeker's low-level tools."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image

from data.config import PipelineConfig, config
from data.prompts import (
    IMAGE_SELECTION_PROMPT,
    SEARCH_RESULT_SELECTION_PROMPT,
    WEB_REGION_SELECTION_PROMPT,
)


class SearchCreditsExhaustedError(RuntimeError):
    """All configured Serper API keys have exhausted their credits."""


def _raise_search_failure(observation: dict[str, Any], label: str) -> None:
    error = observation.get("error")
    message = (
        str(error.get("message") or "")
        if isinstance(error, dict)
        else str(error or "")
    )
    if (
        "credits exhausted for all configured serper api keys"
        in message.casefold()
    ):
        raise SearchCreditsExhaustedError(message)
    raise RuntimeError(f"{label} failed: {error}")


def _valid_bbox(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"x1", "y1", "x2", "y2"}:
        raise ValueError("bbox requires exactly x1, y1, x2, y2")
    bbox = {key: float(coordinate) for key, coordinate in value.items()}
    if not all(0 <= coordinate <= 1 for coordinate in bbox.values()):
        raise ValueError("bbox coordinates must be in [0, 1]")
    if bbox["x1"] >= bbox["x2"] or bbox["y1"] >= bbox["y2"]:
        raise ValueError("bbox requires x1 < x2 and y1 < y2")
    return bbox


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class GroundedEvidenceTools:
    def __init__(
        self,
        generator: Any,
        settings: PipelineConfig = config,
        search_engine: Any | None = None,
        browser_factory: Any | None = None,
        session: requests.Session | None = None,
    ):
        self.generator = generator
        self.settings = settings
        if search_engine is None:
            from openjiuwen_deepsearch.algorithm.mmseeker.tools.search import (
                SearchEngine,
            )

            search_engine = SearchEngine()
        self.search_engine = search_engine
        if browser_factory is None:
            from openjiuwen_deepsearch.algorithm.mmseeker.tools.browser import (
                BrowserRenderer,
            )

            def browser_factory():
                return BrowserRenderer(
                    max_full_page_tiles=settings.max_visual_tiles
                )

        self.browser_factory = browser_factory
        self.session = session or requests.Session()

    def acquire(
        self,
        target: dict[str, Any],
        semantic_path: dict[str, Any],
        asset_directory: Path,
        evidence_number: int,
    ) -> dict[str, Any]:
        asset_directory.mkdir(parents=True, exist_ok=True)
        rewrite_type = target["rewrite_type"]
        if rewrite_type == "text":
            return self._acquire_text_search(
                target, semantic_path, asset_directory, evidence_number
            )
        if not self._use_web_crop_for_image(target, evidence_number):
            return self._acquire_standalone_image(
                target, semantic_path, asset_directory, evidence_number
            )
        return self._acquire_web_visual(
            target, semantic_path, asset_directory, evidence_number
        )

    def _use_web_crop_for_image(
        self, target: dict[str, Any], evidence_number: int
    ) -> bool:
        route_key = (
            f"{self.settings.random_seed}\0{target['target_id']}\0"
            f"{target['search_query']}\0{evidence_number}"
        ).encode()
        route_value = int.from_bytes(
            hashlib.sha256(route_key).digest()[:8], "big"
        )
        unit_value = route_value / (2**64 - 1)
        return unit_value < self.settings.image_web_crop_fraction

    def _download_image(self, url: str, destination: Path) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(
                f"unsupported image URL scheme: {parsed.scheme!r}"
            )
        response = self.session.get(
            url,
            stream=True,
            timeout=self.settings.download_timeout_seconds,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").split(";", 1)[
            0
        ]
        if content_type and not content_type.startswith("image/"):
            raise ValueError(f"URL did not return an image: {content_type}")
        total = 0
        with destination.open("wb") as handle:
            for chunk in response.iter_content(1024 * 128):
                if not chunk:
                    continue
                total += len(chunk)
                if total > self.settings.max_image_bytes:
                    raise ValueError(
                        "downloaded image exceeds DATA_MAX_IMAGE_BYTES"
                    )
                handle.write(chunk)
        try:
            with Image.open(destination) as image:
                image.verify()
        except Exception:
            destination.unlink(missing_ok=True)
            raise

    def _acquire_standalone_image(
        self,
        target: dict[str, Any],
        semantic_path: dict[str, Any],
        asset_directory: Path,
        evidence_number: int,
    ) -> dict[str, Any]:
        observation = self.search_engine.image_search(
            target["search_query"], self.settings.max_search_results
        )
        actions = [
            {
                "loop_turn": 1,
                "type": "IMAGE_SEARCH",
                "input_modality": "text",
                "output_modality": "image_candidates",
                "query": target["search_query"],
                "ok": bool(observation.get("ok")),
                "cache_hit": observation.get("cache_hit"),
            }
        ]
        if not observation.get("ok"):
            _raise_search_failure(observation, "image search")
        results = observation.get("results") or []
        if not results:
            raise RuntimeError("image search returned no results")

        candidates = []
        for result_index, result in enumerate(results):
            image_url = result.get("image_url") or result.get("thumbnail_url")
            if not image_url:
                continue
            temporary_path = (
                asset_directory
                / f"candidate_{evidence_number}_{result_index}.img"
            )
            try:
                self._download_image(image_url, temporary_path)
                with Image.open(temporary_path) as image:
                    converted_path = temporary_path.with_suffix(".png")
                    image.convert("RGB").save(converted_path, "PNG")
                temporary_path.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                temporary_path.unlink(missing_ok=True)
                actions.append(
                    {
                        "type": "DOWNLOAD",
                        "internal": True,
                        "result_index": result_index,
                        "url": image_url,
                        "ok": False,
                        "error": str(exc),
                    }
                )
                continue
            candidates.append(
                {
                    "result_index": result_index,
                    "result": result,
                    "path": converted_path,
                    "image_url": image_url,
                }
            )
            actions.append(
                {
                    "type": "DOWNLOAD",
                    "internal": True,
                    "result_index": result_index,
                    "url": image_url,
                    "ok": True,
                }
            )
            if len(candidates) >= self.settings.max_candidate_images:
                break
        if not candidates:
            return self._text_fallback(
                target=target,
                result=results[0],
                asset_directory=asset_directory,
                evidence_number=evidence_number,
                actions=actions,
                loop_turn=2,
                reason="image search produced no downloadable visual evidence",
                acquisition_route="image_search_fallback",
            )

        try:
            selection = self.generator.generate_json(
                system_prompt=IMAGE_SELECTION_PROMPT,
                payload={
                    "declarative_statement": semantic_path[
                        "declarative_statement"
                    ],
                    "semantic_graph": semantic_path,
                    "target": target,
                    "candidates": [
                        {
                            "image_index": index,
                            "title": candidate["result"].get("title"),
                            "page_url": candidate["result"].get("url"),
                            "image_url": candidate["image_url"],
                        }
                        for index, candidate in enumerate(candidates)
                    ],
                },
                image_paths=[
                    str(candidate["path"]) for candidate in candidates
                ],
                image_labels=[
                    f"Candidate image {index}"
                    for index in range(len(candidates))
                ],
            )
            chosen_index = self._selection_index(selection, len(candidates))
            chosen = candidates[chosen_index]
            selected_path = chosen["path"]

            final_path = (
                asset_directory / f"evidence_{evidence_number:02d}.png"
            )
            shutil.copyfile(selected_path, final_path)
            actions.append(
                {
                    "loop_turn": 2,
                    "type": "SELECT_IMAGE",
                    "input_modality": "image_candidates",
                    "output_modality": "image",
                    "image_index": chosen_index,
                    "ok": True,
                    "reason": selection.get("reason"),
                }
            )
        except (OSError, RuntimeError, ValueError) as exc:
            for candidate in candidates:
                candidate["path"].unlink(missing_ok=True)
            actions.append(
                {
                    "loop_turn": 2,
                    "type": "VISUAL_EVIDENCE_FAILED",
                    "ok": False,
                    "error": str(exc),
                }
            )
            return self._text_fallback(
                target=target,
                result=candidates[0]["result"],
                asset_directory=asset_directory,
                evidence_number=evidence_number,
                actions=actions,
                loop_turn=2,
                reason=str(exc),
                acquisition_route="image_search_fallback",
            )
        for candidate in candidates:
            candidate["path"].unlink(missing_ok=True)
        return self._evidence_record(
            evidence_number=evidence_number,
            evidence_type="image",
            acquisition_route="image_search",
            path=final_path,
            source_url=chosen["result"].get("url") or chosen["image_url"],
            source_image_url=chosen["image_url"],
            query=target["search_query"],
            bbox=None,
            actions=actions,
        )

    def _acquire_text_search(
        self,
        target: dict[str, Any],
        semantic_path: dict[str, Any],
        asset_directory: Path,
        evidence_number: int,
    ) -> dict[str, Any]:
        observation = self.search_engine.search(
            target["search_query"], self.settings.max_search_results
        )
        actions = [
            {
                "loop_turn": 1,
                "type": "SEARCH",
                "input_modality": "text",
                "output_modality": "text_results",
                "query": target["search_query"],
                "ok": bool(observation.get("ok")),
                "cache_hit": observation.get("cache_hit"),
            }
        ]
        results = observation.get("results") or []
        if not observation.get("ok"):
            _raise_search_failure(observation, "web search")
        if not results:
            raise RuntimeError("web search returned no results")
        selected_result = self._select_search_result(
            target, semantic_path, results
        )
        actions.append(
            {
                "type": "SELECT_RESULT",
                "internal": True,
                "url": selected_result["url"],
                "ok": True,
            }
        )
        return self._text_fallback(
            target=target,
            result=selected_result,
            asset_directory=asset_directory,
            evidence_number=evidence_number,
            actions=actions,
            loop_turn=1,
            reason="text replacement uses search result text directly",
            acquisition_route="text_search",
        )

    def _acquire_web_visual(
        self,
        target: dict[str, Any],
        semantic_path: dict[str, Any],
        asset_directory: Path,
        evidence_number: int,
    ) -> dict[str, Any]:
        observation = self.search_engine.search(
            target["search_query"], self.settings.max_search_results
        )
        actions = [
            {
                "loop_turn": 1,
                "type": "SEARCH",
                "input_modality": "text",
                "output_modality": "text_results",
                "query": target["search_query"],
                "ok": bool(observation.get("ok")),
                "cache_hit": observation.get("cache_hit"),
            }
        ]
        results = observation.get("results") or []
        if not observation.get("ok"):
            _raise_search_failure(observation, "web search")
        if not results:
            raise RuntimeError("web search returned no results")
        try:
            selected_result = self._select_search_result(
                target, semantic_path, results
            )
        except (RuntimeError, ValueError) as exc:
            actions.append(
                {
                    "loop_turn": 2,
                    "type": "RESULT_SELECTION_FAILED",
                    "ok": False,
                    "error": str(exc),
                }
            )
            return self._text_fallback(
                target=target,
                result=results[0],
                asset_directory=asset_directory,
                evidence_number=evidence_number,
                actions=actions,
                loop_turn=2,
                reason=str(exc),
                acquisition_route="web_crop_fallback",
            )
        actions.append(
            {
                "type": "SELECT_RESULT",
                "internal": True,
                "url": selected_result["url"],
                "ok": True,
            }
        )

        try:
            browser = self.browser_factory()
            try:
                rendered = browser.open_resource(
                    selected_result["url"],
                    f"data_page_{evidence_number}",
                    {"visual"},
                )
            finally:
                browser.close()
            tile_paths = [
                Path(path)
                for path in (rendered.get("tile_paths") or [])[
                    : self.settings.max_visual_tiles
                ]
            ]
            if not tile_paths:
                raise RuntimeError("opened webpage produced no visual tiles")
            actions.append(
                {
                    "loop_turn": 2,
                    "type": "OPEN",
                    "input_modality": "text_results",
                    "output_modality": "image",
                    "url": selected_result["url"],
                    "ok": True,
                    "tile_count": len(rendered.get("tile_paths") or []),
                    "inspected_tile_count": len(tile_paths),
                }
            )
            region_selection = self.generator.generate_json(
                system_prompt=WEB_REGION_SELECTION_PROMPT,
                payload={
                    "declarative_statement": semantic_path[
                        "declarative_statement"
                    ],
                    "semantic_graph": semantic_path,
                    "target": target,
                    "source_url": selected_result["url"],
                },
                image_paths=[str(path) for path in tile_paths],
                image_labels=[
                    f"Webpage tile {index}" for index in range(len(tile_paths))
                ],
            )
            tile_index = self._selection_index(
                region_selection, len(tile_paths)
            )
            bbox = _valid_bbox(region_selection.get("bbox"))
            if bbox is None:
                raise ValueError("web visual selection requires a bbox")
            from openjiuwen_deepsearch.algorithm.mmseeker.tools.browser import (
                create_crop,
            )

            crop = create_crop(
                str(tile_paths[tile_index]), f"tile_{tile_index}", bbox
            )
            final_path = (
                asset_directory / f"evidence_{evidence_number:02d}.png"
            )
            shutil.copyfile(crop["path"], final_path)
            actions.append(
                {
                    "loop_turn": 3,
                    "type": "CROP",
                    "input_modality": "image",
                    "output_modality": "image",
                    "tile_index": tile_index,
                    "bbox": crop["effective_region"],
                    "ok": True,
                    "reason": region_selection.get("reason"),
                }
            )
        except (OSError, RuntimeError, ValueError) as exc:
            actions.append(
                {
                    "loop_turn": 3,
                    "type": "VISUAL_EVIDENCE_FAILED",
                    "ok": False,
                    "error": str(exc),
                }
            )
            return self._text_fallback(
                target=target,
                result=selected_result,
                asset_directory=asset_directory,
                evidence_number=evidence_number,
                actions=actions,
                loop_turn=3,
                reason=str(exc),
                acquisition_route="web_crop_fallback",
            )
        return self._evidence_record(
            evidence_number=evidence_number,
            evidence_type="crop",
            acquisition_route="web_crop",
            path=final_path,
            source_url=selected_result["url"],
            source_image_url=None,
            query=target["search_query"],
            bbox=crop["effective_region"],
            actions=actions,
        )

    def _text_fallback(
        self,
        *,
        target: dict[str, Any],
        result: dict[str, Any],
        asset_directory: Path,
        evidence_number: int,
        actions: list[dict[str, Any]],
        loop_turn: int,
        reason: str,
        acquisition_route: str,
    ) -> dict[str, Any]:
        source_url = str(result.get("url") or "").strip()
        text = "\n".join(
            value
            for value in (
                str(result.get("title") or "").strip(),
                str(result.get("snippet") or "").strip(),
                source_url,
            )
            if value
        )
        if not text:
            raise RuntimeError("no visual or textual evidence was acquired")
        final_path = asset_directory / f"evidence_{evidence_number:02d}.txt"
        final_path.write_text(text + "\n", encoding="utf-8")
        actions.append(
            {
                "loop_turn": min(3, loop_turn),
                "type": "USE_TEXT_EVIDENCE",
                "input_modality": "text_results",
                "output_modality": "text",
                "ok": True,
                "reason": reason,
            }
        )
        evidence = self._evidence_record(
            evidence_number=evidence_number,
            evidence_type="text",
            acquisition_route=acquisition_route,
            path=final_path,
            source_url=source_url,
            source_image_url=None,
            query=target["search_query"],
            bbox=None,
            actions=actions,
        )
        evidence["text"] = text
        return evidence

    def _select_search_result(
        self,
        target: dict[str, Any],
        semantic_path: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        selection = self.generator.generate_json(
            system_prompt=SEARCH_RESULT_SELECTION_PROMPT,
            payload={
                "declarative_statement": semantic_path[
                    "declarative_statement"
                ],
                "semantic_graph": semantic_path,
                "target": target,
                "results": results,
            },
        )
        selected_url = str(selection.get("url") or "").strip()
        for result in results:
            if str(result.get("url") or "").strip() == selected_url:
                return result
        raise ValueError(
            f"generator returned URL outside search results: {selected_url!r}"
        )

    @staticmethod
    def _selection_index(
        selection: dict[str, Any],
        count: int,
        field: str = "image_index",
    ) -> int:
        if selection.get("accepted") is not True:
            raise ValueError(
                f"generator rejected evidence: {selection.get('reason')}"
            )
        index = selection.get(field)
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < count
        ):
            raise ValueError(f"generator returned invalid {field}: {index!r}")
        return index

    @staticmethod
    def _evidence_record(
        *,
        evidence_number: int,
        evidence_type: str,
        acquisition_route: str,
        path: Path,
        source_url: str,
        source_image_url: str | None,
        query: str,
        bbox: dict[str, float] | None,
        actions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "id": f"evidence_{evidence_number:02d}",
            "type": evidence_type,
            "acquisition_route": acquisition_route,
            "source_url": source_url,
            "source_image_url": source_image_url,
            "content_ref": str(path),
            "sha256": _sha256(path),
            "search_query": query,
            "crop": {"bbox": bbox} if bbox else None,
            "actions": actions,
        }
