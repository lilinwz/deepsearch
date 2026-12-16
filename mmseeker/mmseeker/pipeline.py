"""MMSeeker active evidence-acquisition pipeline."""

from __future__ import annotations

import asyncio
import json
import time
from copy import deepcopy

from mmseeker.agent import Agent
from mmseeker.config import config
from mmseeker.evidence.corpus import LocalEvidenceCorpus
from mmseeker.evidence.extractors import (
    TextEvidenceExtractor,
    VisualEvidenceExtractor,
    split_clean_text,
)
from mmseeker.prompts import SYSTEM_PROMPT
from mmseeker.runtime import BasePipeline
from mmseeker.tools.browser import (
    BrowserError,
    BrowserRenderer,
    create_crop,
    prepare_user_images,
)
from mmseeker.tools.search import SearchEngine
from mmseeker.utils.llm import LLMClient
from mmseeker.utils.trajectory import TrajectoryRecorder

BASE_ACTIONS = (
    "SEARCH",
    "IMAGE_SEARCH",
    "VISUAL_SEARCH",
    "OPEN",
    "READ",
    "CROP",
    "FINISH",
)


class MMSeeker(BasePipeline):
    def __init__(
        self,
        agent,
        search_engine,
        browser=None,
        text_extractor=None,
        visual_extractor=None,
    ):
        super().__init__(
            agent=agent,
            search_engine=search_engine,
            browser=browser or BrowserRenderer(),
            max_steps=config.MAX_STEPS,
            top_k=config.SEARCH_TOP_K,
            step_retry_attempts=1,
            retry_backoff_seconds=30.0,
        )
        self.text_extractor = text_extractor or TextEvidenceExtractor()
        self.visual_extractor = visual_extractor or VisualEvidenceExtractor()

    def _initial_state(self, question, user_image=None, user_images=None):
        state = super()._initial_state(
            question, user_image=user_image, user_images=user_images
        )
        corpus = LocalEvidenceCorpus(state["evidence_store"])
        state["_corpus"] = corpus
        state["evidence_store"] = corpus.objects
        state["pagination"] = None
        state["model_turn_count"] = 0
        state["budgeted_action_count"] = 0
        state["action_budget"] = self.max_steps
        state["extractor_history"] = []
        state["active_image_bindings"] = {}
        state["counters"].update(
            {
                "read": 0,
                "next_page": 0,
                "extractor_calls": 0,
                "extractor_failed_batches": 0,
            }
        )
        return state

    def _next_evidence_id(self, state, kind):
        return state["_corpus"].next_id(kind)

    def _model_metadata(self, state, attached_user_images=None):
        metadata = super()._model_metadata(
            state, attached_user_images=attached_user_images
        )
        remaining = max(0, self.max_steps - state["budgeted_action_count"])
        metadata.update(
            {
                "runtime_version": "mmseeker",
                "model_turn_count": state["model_turn_count"],
                "budgeted_action_count": state["budgeted_action_count"],
                "max_budgeted_actions": self.max_steps,
                "remaining_budgeted_actions": remaining,
                "available_actions": self._available_actions(state),
                "remaining_note": (
                    "NEXT_PAGE and internal extractor calls do not consume the "
                    "main action budget."
                ),
            }
        )
        metadata["max_model_turns"] = self.max_steps
        metadata["remaining_model_turns"] = remaining
        return metadata

    @staticmethod
    def _available_actions(state):
        actions = (
            list(BASE_ACTIONS)
            if state["budgeted_action_count"]
            < state.get("action_budget", 10**9)
            else ["FINISH"]
        )
        if state.get("pagination") is not None:
            actions.append("NEXT_PAGE")
        return actions

    @staticmethod
    def _canonicalize_action(action, state):
        normalized = deepcopy(action)
        if normalized.get("type") == "OPEN" and "target" not in normalized:
            selected = next(
                (
                    result
                    for result in state.get("current_search_results", [])
                    if result.get("rank") == normalized.get("result_id")
                ),
                None,
            )
            if selected is not None:
                normalized.pop("result_id", None)
                normalized["target"] = selected["evidence_id"]
        if normalized.get("type") in {"CROP", "VISUAL_SEARCH"}:
            field = "target" if normalized["type"] == "CROP" else "image"
            value = normalized.get(field)
            if value == "user_image":
                normalized[field] = "question_image_1"
            elif isinstance(value, str) and value.startswith("user_image_"):
                normalized[field] = value.replace(
                    "user_image_", "question_image_", 1
                )
        return normalized

    @staticmethod
    def _action_signature(action, state=None):
        normalized = deepcopy(action)
        if normalized.get("type") in {"SEARCH", "IMAGE_SEARCH"}:
            normalized["query"] = " ".join(
                normalized["query"].split()
            ).casefold()
        elif normalized.get("type") == "OPEN" and state is not None:
            selected = state.get("evidence_store", {}).get(
                normalized.get("target")
            )
            if selected is None:
                selected = next(
                    (
                        result
                        for result in state.get("current_search_results", [])
                        if result.get("rank") == normalized.get("result_id")
                    ),
                    None,
                )
            resolved_url = selected.get("url") if selected else None
            if resolved_url:
                normalized["resolved_url"] = resolved_url
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _active_image_ids(state, current_image):
        paths = (
            list(current_image)
            if isinstance(current_image, (list, tuple))
            else ([current_image] if current_image else [])
        )
        if not paths:
            return []
        bindings = state.get("active_image_bindings") or {}
        if all(path in bindings for path in paths):
            return [bindings[path] for path in paths]
        return BasePipeline._active_image_ids(state, current_image)

    @staticmethod
    def _update_active_image_bindings(state, current_image, observation):
        paths = (
            list(current_image)
            if isinstance(current_image, (list, tuple))
            else ([current_image] if current_image else [])
        )
        if not paths:
            state["active_image_bindings"] = {}
            return
        image_ids = list((observation or {}).get("image_ids") or [])
        if len(image_ids) == len(paths):
            state["active_image_bindings"] = dict(zip(paths, image_ids))
            return
        evidence_id = (observation or {}).get("evidence_id")
        evidence = state.get("evidence_store", {}).get(evidence_id, {})
        if len(paths) == 1 and evidence.get("type") in {
            "question_image",
            "image",
            "crop",
        }:
            state["active_image_bindings"] = {paths[0]: evidence_id}
            return
        previous = state.get("active_image_bindings") or {}
        state["active_image_bindings"] = {
            path: previous[path] for path in paths if path in previous
        }

    def _recorder(self, question, user_images=None):
        model_name = getattr(
            getattr(self.agent, "llm", None), "model_name", "test-agent"
        )
        return TrajectoryRecorder(
            question=question,
            model_name=model_name,
            system_prompt=SYSTEM_PROMPT,
            sampling={"temperature": 0.0, "max_tokens": self.agent.max_tokens},
            budgets={
                "step_unit": "budgeted_action",
                "max_budgeted_actions": self.max_steps,
                "next_page_cost": 0,
                "extractor_call_cost": 0,
                "trajectory_timeout_seconds": config.TRAJECTORY_TIMEOUT_SECONDS,
            },
            browser_config=getattr(
                self.browser, "browser_config", config.browser_fingerprint
            ),
            user_images=user_images or [],
        )

    @staticmethod
    def _modalities(action):
        return (
            {"text", "visual"}
            if action["modality"] == "all"
            else {action["modality"]}
        )

    def _resolve_open_target(self, action, state):
        target = action.get("target")
        if target:
            selected = state["evidence_store"].get(target)
        else:
            selected = next(
                (
                    result
                    for result in state["current_search_results"]
                    if result.get("rank") == action.get("result_id")
                ),
                None,
            )
        if not selected or selected.get("type") != "search_result":
            return None
        return selected

    def _materialize_page(self, state, page_id, modalities):
        corpus = state["_corpus"]
        page = corpus.require(page_id)
        missing = {
            modality
            for modality in modalities
            if not corpus.representation_ids(page_id, modality)
        }
        if not missing:
            return {"materialized": [], "reused": sorted(modalities)}
        result = self.browser.open_resource(page["url"], page_id, missing)
        page["title"] = result["metadata"].get("title") or page.get("title")
        page["metadata"] = deepcopy(result["metadata"])
        materialized = []
        if "text" in missing:
            text_id = corpus.add_text(
                page_id=page_id,
                text=result.get("text", ""),
                metadata={
                    "url": page["url"],
                    "title": page.get("title"),
                    "cleaning": "visible-text-whitespace-v1",
                },
            )
            materialized.append(text_id)
        if "visual" in missing:
            tile_regions = result.get("tile_regions") or []
            images = []
            for index, path in enumerate(result.get("tile_paths") or []):
                tile_region = (
                    tile_regions[index] if index < len(tile_regions) else {}
                )
                images.append(
                    {
                        "path": path,
                        "url": page["url"],
                        "source_page": page_id,
                        "tile_index": index,
                        "tile_region": deepcopy(tile_region),
                    }
                )
            render_id, image_ids = corpus.add_render(
                page_id=page_id,
                images=images,
                metadata={
                    **deepcopy(result["metadata"]),
                    "full_page_path": result.get("screenshot_path"),
                },
            )
            materialized.extend([render_id, *image_ids])
        return {
            "materialized": materialized,
            "reused": sorted(modalities - missing),
        }

    @staticmethod
    def _search_text(evidence):
        parts = []
        for result in evidence.get("results") or []:
            title = str(result.get("title") or "").strip()
            snippet = str(result.get("snippet") or "").strip()
            url = str(result.get("url") or "").strip()
            parts.append(
                "\n".join(value for value in (title, snippet, url) if value)
            )
        return "\n\n".join(parts)

    def _text_source(self, state, evidence_id):
        corpus = state["_corpus"]
        evidence = corpus.require(evidence_id)
        evidence_type = evidence.get("type")
        if evidence_type == "webpage":
            text_ids = corpus.representation_ids(evidence_id, "text")
            if not text_ids:
                raise ValueError(
                    f"{evidence_id!r} has no stored text representation"
                )
            text_id = text_ids[0]
            return text_id, corpus.require(text_id).get("text", "")
        if evidence_type in {"webpage_text", "text_span"}:
            return evidence_id, evidence.get("text", "")
        if evidence_type in {
            "search_results",
            "image_search_results",
            "visual_search_results",
        }:
            return evidence_id, self._search_text(evidence)
        if evidence_type == "search_result":
            return evidence_id, "\n".join(
                str(evidence.get(key) or "").strip()
                for key in ("title", "snippet", "url")
                if evidence.get(key)
            )
        raise ValueError(
            f"{evidence_id!r} has no readable text representation"
        )

    def _visual_sources(self, state, evidence_id):
        corpus = state["_corpus"]
        evidence = corpus.require(evidence_id)
        evidence_type = evidence.get("type")
        if evidence_type == "webpage":
            render_ids = corpus.representation_ids(evidence_id, "visual")
            if not render_ids:
                raise ValueError(
                    f"{evidence_id!r} has no stored visual representation"
                )
            render_id = render_ids[0]
            render = corpus.require(render_id)
            return [
                corpus.require(image_id)
                for image_id in render.get("image_ids") or []
            ]
        if evidence_type == "webpage_render":
            return [
                corpus.require(image_id)
                for image_id in evidence.get("image_ids") or []
            ]
        if evidence_type in {"image", "crop", "question_image"}:
            return [evidence]
        raise ValueError(
            f"{evidence_id!r} has no readable visual representation"
        )

    @staticmethod
    def _region_iou(first, second):
        intersection_width = max(
            0.0,
            min(first["x2"], second["x2"]) - max(first["x1"], second["x1"]),
        )
        intersection_height = max(
            0.0,
            min(first["y2"], second["y2"]) - max(first["y1"], second["y1"]),
        )
        intersection = intersection_width * intersection_height
        first_area = (first["x2"] - first["x1"]) * (first["y2"] - first["y1"])
        second_area = (second["x2"] - second["x1"]) * (
            second["y2"] - second["y1"]
        )
        union = first_area + second_area - intersection
        return intersection / union if union else 0.0

    @staticmethod
    def _page_region(image, bbox):
        tile = image.get("tile_region") or {}
        document_height = tile.get("document_height")
        top = tile.get("top")
        height = tile.get("height")
        if not document_height or top is None or not height:
            return dict(bbox)
        return {
            "x1": bbox["x1"],
            "x2": bbox["x2"],
            "y1": (top + bbox["y1"] * height) / document_height,
            "y2": (top + bbox["y2"] * height) / document_height,
        }

    def _focused_text(self, state, evidence_id, query):
        corpus = state["_corpus"]
        source_id, text = self._text_source(state, evidence_id)
        extraction = self.text_extractor.extract(text, query)
        span_rows = []
        for span in extraction["spans"]:
            span_id = corpus.add_span(
                source_text_id=source_id,
                text=span["text"],
                start=span["start"],
                end=span["end"],
                query=query,
            )
            span_rows.append(
                {
                    "evidence_id": span_id,
                    "text": span["text"],
                    "position": {"start": span["start"], "end": span["end"]},
                }
            )
        self._record_extractor(state, "text", evidence_id, query, extraction)
        return {
            "spans": span_rows,
            "incomplete": extraction["incomplete"],
            "failed_batches": extraction["failed_batches"],
            "batch_count": extraction["batch_count"],
        }

    def _focused_visual(self, state, evidence_id, query):
        corpus = state["_corpus"]
        images = self._visual_sources(state, evidence_id)
        extraction = self.visual_extractor.extract(images, query)
        images_by_id = {image["evidence_id"]: image for image in images}
        selected_page_regions = []
        crops = []
        crop_failures = []
        for region_index, region in enumerate(extraction["regions"]):
            image = images_by_id[region["image_id"]]
            page_region = self._page_region(image, region["bbox"])
            if any(
                self._region_iou(page_region, existing) >= 0.9
                for existing in selected_page_regions
            ):
                continue
            try:
                crop = create_crop(
                    image["path"], image["evidence_id"], region["bbox"]
                )
            except BrowserError as exc:
                crop_failures.append(
                    {"region_index": region_index, "error": exc.to_dict()}
                )
                continue
            selected_page_regions.append(page_region)
            crop["page_region"] = page_region
            crop_id = corpus.add_crop(
                parent_id=image["evidence_id"],
                crop=crop,
                query=query,
                batch_index=region["batch_index"],
            )
            crops.append(
                {
                    "evidence_id": crop_id,
                    "source_image_id": image["evidence_id"],
                    "region": region["bbox"],
                    "page_region": page_region,
                    "path": crop["path"],
                }
            )
            state["crops"][crop_id] = {
                **deepcopy(crop),
                "internal_crop_id": crop["crop_id"],
                "crop_id": crop_id,
                "parent_image_id": image["evidence_id"],
                "source_image_id": image["evidence_id"],
                "source_page": image.get("source_page"),
            }
        self._record_extractor(state, "visual", evidence_id, query, extraction)
        return {
            "crops": [
                {key: value for key, value in crop.items() if key != "path"}
                for crop in crops
            ],
            "image_ids": [crop["evidence_id"] for crop in crops],
            "image_paths": [crop["path"] for crop in crops],
            "incomplete": bool(extraction["incomplete"] or crop_failures),
            "failed_batches": extraction["failed_batches"],
            "crop_failures": crop_failures,
            "batch_count": extraction["batch_count"],
        }

    @staticmethod
    def _record_extractor(state, modality, evidence_id, query, extraction):
        calls = deepcopy(extraction.get("calls") or [])
        state["extractor_history"].append(
            {
                "modality": modality,
                "evidence_id": evidence_id,
                "query": query,
                "calls": calls,
            }
        )
        state["counters"]["extractor_calls"] += len(calls)
        state["counters"]["extractor_failed_batches"] += len(
            extraction.get("failed_batches") or []
        )

    def _full_pages(self, state, evidence_id, modality):
        text_pages = []
        visual_pages = []
        if modality in {"text", "all"}:
            source_id, text = self._text_source(state, evidence_id)
            text_pages = [
                {
                    "source_text_id": source_id,
                    "text": chunk["text"],
                    "position": {
                        "start": chunk["start"],
                        "end": chunk["end"],
                    },
                }
                for chunk in split_clean_text(text)
            ] or [{"source_text_id": source_id, "text": "", "position": {}}]
        if modality in {"visual", "all"}:
            images = self._visual_sources(state, evidence_id)
            batch_size = max(1, config.VISUAL_TILES_PER_BATCH)
            visual_pages = [
                [
                    image["evidence_id"]
                    for image in images[start : start + batch_size]
                ]
                for start in range(0, len(images), batch_size)
            ] or [[]]
        page_count = max(len(text_pages), len(visual_pages))
        pages = []
        for index in range(page_count):
            pages.append(
                {
                    "text": text_pages[index]
                    if index < len(text_pages)
                    else None,
                    "image_ids": (
                        visual_pages[index]
                        if index < len(visual_pages)
                        else []
                    ),
                }
            )
        return pages

    def _serve_full_page(self, state):
        session = state.get("pagination")
        if session is None:
            return self._budget_error(
                "next_page_unavailable",
                "There is no active full-reading session",
            ), None
        page = session["pages"][session["index"]]
        corpus = state["_corpus"]
        image_ids = list(page.get("image_ids") or [])
        image_paths = [
            corpus.require(image_id)["path"] for image_id in image_ids
        ]
        has_next_page = session["index"] + 1 < len(session["pages"])
        observation = self._text_observation(
            "evidence_full_page",
            {
                "ok": True,
                "evidence_id": session["evidence_id"],
                "modality": session["modality"],
                "page": session["index"] + 1,
                "page_count": len(session["pages"]),
                "has_next_page": has_next_page,
                "text": page.get("text"),
                "image_ids": image_ids,
            },
        )
        if not has_next_page:
            state["pagination"] = None
        return observation, image_paths or None

    def _start_full(self, state, evidence_id, modality):
        pages = self._full_pages(state, evidence_id, modality)
        state["pagination"] = {
            "evidence_id": evidence_id,
            "modality": modality,
            "pages": pages,
            "index": 0,
        }
        return self._serve_full_page(state)

    @staticmethod
    def _validate_stored_modalities(state, evidence_id, modality):
        corpus = state["_corpus"]
        evidence = corpus.require(evidence_id)
        evidence_type = evidence.get("type")
        requested = {"text", "visual"} if modality == "all" else {modality}
        available = set()
        if evidence_type == "webpage":
            available = {
                value
                for value in ("text", "visual")
                if corpus.representation_ids(evidence_id, value)
            }
        elif evidence_type in {
            "webpage_text",
            "text_span",
            "search_results",
            "image_search_results",
            "visual_search_results",
            "search_result",
        }:
            available = {"text"}
        elif evidence_type in {
            "webpage_render",
            "image",
            "crop",
            "question_image",
        }:
            available = {"visual"}
        missing = requested - available
        if missing:
            raise ValueError(
                f"{evidence_id!r} does not contain stored "
                f"{', '.join(sorted(missing))} evidence"
            )

    def _read_opened(self, action, state):
        evidence_id = action["evidence_id"]
        if evidence_id not in state["evidence_store"]:
            return self._budget_error(
                "unknown_evidence_id",
                f"evidence_id {evidence_id!r} is not stored",
            ), None
        self._validate_stored_modalities(
            state, evidence_id, action["modality"]
        )
        state["counters"]["read"] += 1
        if action["mode"] == "full":
            return self._start_full(state, evidence_id, action["modality"])

        payload = {}
        image_paths = []
        incomplete = False
        if action["modality"] in {"text", "all"}:
            text_result = self._focused_text(
                state, evidence_id, action["query"]
            )
            payload["text"] = text_result
            incomplete = incomplete or text_result["incomplete"]
        if action["modality"] in {"visual", "all"}:
            visual_result = self._focused_visual(
                state, evidence_id, action["query"]
            )
            image_paths.extend(visual_result.pop("image_paths"))
            payload["visual"] = visual_result
            incomplete = incomplete or visual_result["incomplete"]
        observation = self._text_observation(
            "evidence_focused",
            {
                "ok": True,
                "evidence_id": evidence_id,
                "modality": action["modality"],
                "query": action["query"],
                "incomplete": incomplete,
                **payload,
            },
        )
        combined_ids = []
        if payload.get("visual"):
            combined_ids.extend(payload["visual"].get("image_ids") or [])
        observation["image_ids"] = combined_ids
        return observation, image_paths or None

    def _read(self, action, state):
        evidence_id = action["evidence_id"]
        corpus = state["_corpus"]
        evidence = corpus.get(evidence_id)
        if evidence is None:
            return self._budget_error(
                "unknown_evidence_id",
                f"evidence_id {evidence_id!r} is not stored",
            ), None
        state["counters"]["read"] += 1
        evidence_type = evidence.get("type")
        if evidence_type == "webpage":
            has_text = bool(corpus.representation_ids(evidence_id, "text"))
            has_visual = bool(corpus.representation_ids(evidence_id, "visual"))
            if not has_text and not has_visual:
                return self._budget_error(
                    "empty_evidence",
                    f"webpage {evidence_id!r} has no stored representation",
                ), None
            modality = (
                "all"
                if has_text and has_visual
                else "text"
                if has_text
                else "visual"
            )
            return self._start_full(state, evidence_id, modality)
        if evidence_type == "webpage_render":
            return self._start_full(state, evidence_id, "visual")
        if evidence_type in {"image", "crop", "question_image"}:
            payload = deepcopy(evidence)
            image_path = payload.pop("path", None)
            return self._text_observation(
                "evidence_read",
                {
                    "ok": True,
                    "evidence_id": evidence_id,
                    "evidence": payload,
                    "image_ids": [evidence_id] if image_path else [],
                },
            ), image_path
        if evidence_type in {
            "webpage_text",
            "text_span",
            "search_results",
            "image_search_results",
            "visual_search_results",
            "search_result",
        }:
            return self._start_full(state, evidence_id, "text")
        return self._text_observation(
            "evidence_read",
            {
                "ok": True,
                "evidence_id": evidence_id,
                "evidence": deepcopy(evidence),
            },
        ), None

    def _open(self, action, state):
        selected = self._resolve_open_target(action, state)
        if selected is None:
            return self._budget_error(
                "unknown_result_id", "OPEN requires a stored search result"
            ), None
        if not selected.get("url"):
            observation = self._budget_error(
                "invalid_open_target",
                "The selected search result has no URL and cannot be opened",
            )
            observation["guidance"] = (
                "Choose another stored search result with a URL, or use SEARCH "
                "to find a different source."
            )
            return observation, None
        state["counters"]["open"] += 1
        corpus = state["_corpus"]
        page_id, created = corpus.register_page(
            url=selected["url"],
            source_id=selected["evidence_id"],
            title=selected.get("title"),
        )
        read_action = {
            "type": "READ",
            "evidence_id": page_id,
            "modality": action["modality"],
            "mode": action["mode"],
        }
        if "query" in action:
            read_action["query"] = action["query"]
        try:
            materialization = self._materialize_page(
                state, page_id, self._modalities(action)
            )
            observation, images = self._read_opened(read_action, state)
        except (
            BrowserError,
            KeyError,
            ValueError,
        ) as exc:
            error = (
                exc.to_dict()
                if isinstance(exc, BrowserError)
                else {
                    "code": "open_read_failed",
                    "message": str(exc),
                }
            )
            return self._text_observation(
                "tool_error",
                {
                    "ok": False,
                    "error": error,
                    "guidance": (
                        "Choose a different result, source, modality, or access "
                        "mode based on the reported error."
                    ),
                },
            ), None
        observation["opened_from"] = selected["evidence_id"]
        observation["page_evidence_id"] = page_id
        observation["page_created"] = created
        observation["materialization"] = materialization
        return observation, images

    def _execute(self, action, state):
        if action["type"] == "NEXT_PAGE":
            session = state.get("pagination")
            if session is None:
                return self._budget_error(
                    "next_page_unavailable",
                    "NEXT_PAGE is not currently available",
                ), None
            session["index"] += 1
            state["counters"]["next_page"] += 1
            return self._serve_full_page(state)
        if action["type"] == "OPEN":
            return self._open(action, state)
        if action["type"] == "READ":
            try:
                return self._read(action, state)
            except (
                BrowserError,
                KeyError,
                ValueError,
            ) as exc:
                error = (
                    exc.to_dict()
                    if isinstance(exc, BrowserError)
                    else {
                        "code": "read_failed",
                        "message": str(exc),
                    }
                )
                return self._text_observation(
                    "tool_error", {"ok": False, "error": error}
                ), None
        return super()._execute(action, state)

    def run(self, question, user_img=None):
        user_images = prepare_user_images(user_img)
        state = self._initial_state(question, user_images=user_images)
        self.last_trajectory_path = None
        recorder = (
            self._recorder(question, user_images)
            if config.SAVE_TRAJECTORY
            else None
        )
        started = time.monotonic()
        current_image = None
        answer = None
        source_urls = []
        termination_reason = None
        consecutive_invalid = 0

        try:
            while True:
                if (
                    time.monotonic() - started
                    >= config.TRAJECTORY_TIMEOUT_SECONDS
                ):
                    termination_reason = "trajectory_timeout"
                    break
                if (
                    state["budgeted_action_count"] >= self.max_steps
                    and state.get("pagination") is None
                ):
                    termination_reason = "max_budgeted_actions"
                    break

                state["model_turn_count"] += 1
                state["step"] = state["model_turn_count"]
                call_started = time.monotonic()
                attached_user_images = self._model_user_inputs(state)
                metadata = self._model_metadata(state, attached_user_images)
                raw, thought, note_updates, action, parse_error = (
                    self._step_with_retry(
                        question,
                        deepcopy(state["textual_history"]),
                        metadata,
                        notes=deepcopy(state["notes"]),
                        active_observation=deepcopy(
                            state["active_observation"]
                        ),
                        active_image_ids=self._active_image_ids(
                            state, current_image
                        ),
                        user_image=self._agent_image_argument(
                            attached_user_images
                        ),
                        current_image=current_image,
                    )
                )
                raw_outputs = [raw]
                model_thoughts = [thought]
                validation_errors = []
                if action is None:
                    validation_errors.append(
                        {
                            "attempt": 1,
                            "scope": "output",
                            "message": parse_error,
                        }
                    )
                    repaired = self._step_with_retry(
                        question,
                        deepcopy(state["textual_history"]),
                        metadata,
                        notes=deepcopy(state["notes"]),
                        active_observation=deepcopy(
                            state["active_observation"]
                        ),
                        active_image_ids=self._active_image_ids(
                            state, current_image
                        ),
                        user_image=self._agent_image_argument(
                            attached_user_images
                        ),
                        current_image=current_image,
                        repair_error=parse_error,
                    )
                    (
                        repaired_raw,
                        thought,
                        note_updates,
                        action,
                        parse_error,
                    ) = repaired
                    raw_outputs.append(repaired_raw)
                    model_thoughts.append(thought)

                if action is None:
                    observation = self._budget_error(
                        "invalid_action", parse_error or "invalid model action"
                    )
                    next_image = current_image
                    consecutive_invalid += 1
                    state["counters"]["invalid"] += 1
                    state["counters"]["parse_invalid"] += 1
                else:
                    try:
                        self._apply_note_updates(state, note_updates)
                    except ValueError as exc:
                        note_updates = []
                        validation_errors.append(
                            {
                                "attempt": len(raw_outputs),
                                "scope": "note_updates",
                                "message": str(exc),
                            }
                        )
                    action = self._canonicalize_action(action, state)
                    state["action_history"].append(deepcopy(action))
                    available = self._available_actions(state)
                    if action["type"] not in available:
                        observation = self._budget_error(
                            "action_unavailable",
                            f"{action['type']} is not currently available",
                        )
                        next_image = current_image
                        consecutive_invalid += 1
                        state["counters"]["policy_rejection"] += 1
                    elif action["type"] == "FINISH":
                        if (
                            config.REQUIRE_RETRIEVAL_BEFORE_FINISH
                            and not state["search_history"]
                        ):
                            observation = self._budget_error(
                                "retrieval_required_before_finish",
                                "FINISH requires successful retrieval first",
                            )
                            next_image = current_image
                            consecutive_invalid += 1
                            state["counters"]["policy_rejection"] += 1
                        else:
                            state["pagination"] = None
                            answer = action["answer"]
                            source_urls = self._resolve_source_urls(
                                state, action.get("source_urls", [])
                            )
                            termination_reason = "model_finish"
                            observation = {
                                "observation_type": "finish",
                                "ok": True,
                            }
                            next_image = None
                    else:
                        if action["type"] != "NEXT_PAGE":
                            state["pagination"] = None
                            state["budgeted_action_count"] += 1
                        action_signature = self._action_signature(
                            action, state
                        )
                        if (
                            action_signature
                            in state["failed_action_signatures"]
                        ):
                            observation = self._budget_error(
                                "repeated_failed_action",
                                "This exact action already failed; choose a "
                                "different tool, target, query, or region",
                            )
                            next_image = current_image
                            state["counters"]["duplicate_action"] += 1
                        elif (
                            action["type"]
                            in {"SEARCH", "IMAGE_SEARCH", "VISUAL_SEARCH"}
                            and action_signature
                            in state["successful_action_signatures"]
                        ):
                            observation = self._budget_error(
                                "repeated_successful_action",
                                "This action already succeeded; use READ on its "
                                "evidence ID instead",
                            )
                            next_image = current_image
                            state["counters"]["duplicate_action"] += 1
                        else:
                            observation, next_image = self._execute(
                                action, state
                            )
                            if observation.get("ok", True) and action[
                                "type"
                            ] in {
                                "SEARCH",
                                "IMAGE_SEARCH",
                                "VISUAL_SEARCH",
                            }:
                                state["successful_action_signatures"][
                                    action_signature
                                ] = {
                                    "step": state["model_turn_count"],
                                    "evidence_ids": self._evidence_refs(
                                        observation
                                    ),
                                }
                            elif not observation.get("ok", True):
                                state["failed_action_signatures"][
                                    action_signature
                                ] = {
                                    "step": state["model_turn_count"],
                                    "code": (
                                        (observation.get("error") or {}).get(
                                            "code"
                                        )
                                    ),
                                }
                        consecutive_invalid = (
                            0
                            if observation.get("ok", True)
                            else consecutive_invalid + 1
                        )
                        if not observation.get("ok", True):
                            state["counters"]["tool_failure"] += 1

                self._update_active_image_bindings(
                    state, next_image, observation
                )
                state["active_observation"] = deepcopy(observation)
                state["textual_history"].append(
                    self._history_entry(
                        state["model_turn_count"], action, observation
                    )
                )
                if recorder:
                    recorder.record_step(
                        state["model_turn_count"],
                        raw_outputs,
                        action,
                        observation,
                        (time.monotonic() - call_started) * 1000,
                        model_images=self._model_images(
                            attached_user_images, current_image
                        ),
                        observation_image=next_image,
                        error=(
                            observation.get("error")
                            if not observation.get("ok", True)
                            else None
                        ),
                        model_thoughts=model_thoughts,
                        note_updates=note_updates,
                        model_input=deepcopy(self.agent.last_model_input),
                        model_inputs=deepcopy(self.agent.last_model_inputs),
                        validation_errors=validation_errors,
                    )
                current_image = next_image
                if answer is not None:
                    break
                if (
                    consecutive_invalid
                    >= config.MAX_CONSECUTIVE_INVALID_ACTIONS
                ):
                    termination_reason = "consecutive_invalid_actions"
                    break

            if answer is None:
                state["model_turn_count"] += 1
                metadata = self._model_metadata(state)
                metadata["available_actions"] = ["FINISH"]
                raw, thought, _, forced_action, error = self._step_with_retry(
                    question,
                    deepcopy(state["textual_history"]),
                    metadata,
                    notes=deepcopy(state["notes"]),
                    active_observation=deepcopy(state["active_observation"]),
                    active_image_ids=self._active_image_ids(
                        state, current_image
                    ),
                    user_image=self._agent_image_argument(
                        self._model_user_inputs(state, force_all=True)
                    ),
                    current_image=current_image,
                    force_finish=True,
                )
                if forced_action and forced_action["type"] == "FINISH":
                    answer = forced_action["answer"]
                    source_urls = self._resolve_source_urls(
                        state, forced_action.get("source_urls", [])
                    )
                    state["counters"]["forced_finish"] += 1
                    termination_reason = f"{termination_reason}_forced_finish"
                else:
                    answer = "Unable to complete the answer within the inference budget."
                    termination_reason = (
                        f"{termination_reason}_forced_termination"
                    )
                if recorder:
                    recorder.record_step(
                        state["model_turn_count"],
                        [raw],
                        forced_action,
                        {
                            "observation_type": "forced_finish",
                            "ok": bool(
                                forced_action
                                and forced_action["type"] == "FINISH"
                            ),
                        },
                        0,
                        error=(
                            None
                            if forced_action
                            and forced_action["type"] == "FINISH"
                            else {
                                "code": "forced_finish_failed",
                                "message": error or "FINISH required",
                            }
                        ),
                        model_thoughts=[thought],
                        model_input=deepcopy(self.agent.last_model_input),
                    )
        finally:
            self.browser.close()

        state["final_answer"] = answer
        state["source_urls"] = source_urls
        state["termination_reason"] = termination_reason
        state["evidence_store"] = state["_corpus"].snapshot()
        state.pop("_corpus", None)
        self.last_trajectory = state
        if recorder:
            recorder.data["inference_state"] = deepcopy(state)
            recorder.data["extractor_history"] = deepcopy(
                state["extractor_history"]
            )
            recorder.finish(
                answer,
                termination_reason,
                state["counters"],
                source_urls=source_urls,
            )
            self.last_trajectory_path = recorder.export()
        return answer

    async def arun(self, question, user_img=None):
        return await asyncio.to_thread(
            self.run,
            question,
            user_img=user_img,
        )


def build_system():
    llm_client = LLMClient(
        model_name=config.MODEL_NAME,
        base_url=config.OPENAI_BASE_URL,
        api_key=config.OPENAI_API_KEY,
    )
    extractor_client = LLMClient(
        model_name=config.EXTRACTOR_MODEL_NAME,
        base_url=config.OPENAI_BASE_URL,
        api_key=config.OPENAI_API_KEY,
    )
    return MMSeeker(
        agent=Agent(llm_client, max_tokens=config.MAX_GENERATION_TOKENS),
        search_engine=SearchEngine(),
        browser=BrowserRenderer(),
        text_extractor=TextEvidenceExtractor(extractor_client),
        visual_extractor=VisualEvidenceExtractor(extractor_client),
    )


if __name__ == "__main__":
    system = build_system()
    print(system.run("What is shown on the official example page?"))
