"""Shared interaction runtime for MMSeeker."""

from __future__ import annotations

import asyncio
import json
import time
from copy import deepcopy
from urllib.parse import urlparse

from mmseeker.config import config
from mmseeker.prompts import SYSTEM_PROMPT
from mmseeker.tools.browser import (
    BrowserError,
    BrowserRenderer,
    create_crop,
    prepare_user_images,
)
from mmseeker.utils.diagnostics import DUPLICATE_ACTION_CODES
from mmseeker.utils.trajectory import TrajectoryRecorder


class FatalSerperError(RuntimeError):
    """Abort the whole batch when the Serper service cannot serve requests."""


class BasePipeline:
    def __init__(
        self,
        agent,
        search_engine,
        browser=None,
        max_steps=None,
        top_k=None,
        step_retry_attempts=1,
        retry_backoff_seconds=30.0,
    ):
        self.agent = agent
        self.search_engine = search_engine
        self.browser = browser or BrowserRenderer()
        self.max_steps = max_steps or config.MAX_STEPS
        self.top_k = top_k or config.SEARCH_TOP_K
        self.step_retry_attempts = max(1, step_retry_attempts)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.last_trajectory = None
        self.last_trajectory_path = None

    def _initial_state(self, question, user_image=None, user_images=None):
        if user_images is None:
            if isinstance(user_image, (list, tuple)):
                user_images = list(user_image)
            elif user_image:
                user_images = [user_image]
            else:
                user_images = []
        return {
            "question": question,
            "user_images": deepcopy(user_images),
            "question_images": deepcopy(user_images),
            # Backward-compatible alias used by older trajectory consumers.
            "user_image": deepcopy(user_images[0]) if user_images else None,
            "step": 0,
            "search_history": [],
            "current_search_results": [],
            "current_page": None,
            "current_visual": None,
            "page_history": [],
            "textual_history": [],
            "action_history": [],
            "visual_observation_history": [],
            "crops": {},
            "notes": {},
            "evidence_store": {
                f"question_image_{index}": {
                    "evidence_id": f"question_image_{index}",
                    "type": "question_image",
                    "path": image.get("model_path") or image.get("path"),
                    "source_image_id": image["image_id"],
                    "width": image.get("width"),
                    "height": image.get("height"),
                }
                for index, image in enumerate(user_images, start=1)
            },
            "active_observation": {},
            "next_evidence_number": 1,
            "successful_action_signatures": {},
            "failed_action_signatures": {},
            "failed_open_sources": {},
            "user_image_coverage": {
                image["image_id"]: {
                    "label": f"user_image_{index}",
                    "attached_calls": 0,
                    "crop_calls": 0,
                    "visual_search_calls": 0,
                }
                for index, image in enumerate(user_images, start=1)
            },
            "counters": {
                "search": 0,
                "image_search": 0,
                "visual_search": 0,
                "open": 0,
                "crop": 0,
                "invalid": 0,
                "parse_invalid": 0,
                "policy_rejection": 0,
                "tool_failure": 0,
                "duplicate_action": 0,
                "forced_finish": 0,
                "page_failures": 0,
            },
        }

    def _model_metadata(self, state, attached_user_images=None):
        used_note_characters = sum(
            len(note.get("text", "")) for note in state["notes"].values()
        )
        return {
            "step": state["step"],
            "max_model_turns": self.max_steps,
            "remaining_model_turns": max(0, self.max_steps - state["step"]),
            "requirements": {
                "retrieval_required_before_finish": (
                    config.REQUIRE_RETRIEVAL_BEFORE_FINISH
                ),
                "retrieval_completed": bool(state["search_history"]),
                "multi_image_coverage_required": False,
                "uncovered_question_images": self._uncovered_user_images(
                    state
                ),
            },
            "note_limits": {
                "max_notes": config.NOTE_MAX_COUNT,
                "max_characters_per_note": config.NOTE_MAX_CHARACTERS,
                "max_total_characters": config.NOTE_TOTAL_CHARACTERS,
                "used_total_characters": used_note_characters,
                "remaining_total_characters": max(
                    0, config.NOTE_TOTAL_CHARACTERS - used_note_characters
                ),
            },
            "remaining_note": "The model-turn limit is the only action budget.",
        }

    @staticmethod
    def _text_observation(kind, payload):
        return {"observation_type": kind, **payload}

    @classmethod
    def _history_entry(cls, step, action, observation):
        return cls._compact_record(step, action, observation)

    @staticmethod
    def _model_images(user_images, current_web_visual):
        if isinstance(user_images, str):
            user_images = [user_images]
        result = {}
        for index, image in enumerate(user_images or [], start=1):
            if isinstance(image, dict):
                result[image.get("label", f"user_image_{index}")] = image[
                    "path"
                ]
            else:
                result[f"user_image_{index}"] = image
        current_visuals = (
            list(current_web_visual)
            if isinstance(current_web_visual, (list, tuple))
            else ([current_web_visual] if current_web_visual else [])
        )
        for index, path in enumerate(current_visuals, start=1):
            if path not in result.values():
                label = (
                    "current_web_visual"
                    if len(current_visuals) == 1
                    else f"current_page_tile_{index}_of_{len(current_visuals)}"
                )
                result[label] = path
        return result

    @staticmethod
    def _model_user_inputs(state, force_all=False):
        selected = []
        for index, image in enumerate(state.get("user_images") or [], start=1):
            selected.append(
                {
                    "index": index,
                    "label": f"question_image_{index}",
                    "image_id": image["image_id"],
                    "path": image.get("model_path") or image["path"],
                }
            )
        return selected

    @staticmethod
    def _agent_image_argument(attached_user_images):
        paths = [image["path"] for image in attached_user_images]
        if len(paths) == 1:
            return paths[0]
        return paths or None

    @staticmethod
    def _active_image_ids(state, current_image):
        paths = (
            list(current_image)
            if isinstance(current_image, (list, tuple))
            else ([current_image] if current_image else [])
        )
        if not paths:
            return []
        observation = state.get("active_observation") or {}
        image_ids = list(observation.get("image_ids") or [])
        if len(image_ids) == len(paths):
            return image_ids
        evidence_id = observation.get("evidence_id")
        evidence = state.get("evidence_store", {}).get(evidence_id, {})
        if len(paths) == 1 and evidence.get("type") in {
            "question_image",
            "image",
            "crop",
        }:
            return [evidence_id]
        current_id = (state.get("current_visual") or {}).get("image_id")
        current = state.get("evidence_store", {}).get(current_id, {})
        if current.get("type") == "page":
            image_ids = list(current.get("image_ids") or [])
            if len(image_ids) == len(paths):
                return image_ids
        if len(paths) == 1 and current_id in state.get("evidence_store", {}):
            return [current_id]
        raise ValueError("current visual has no stable evidence ID mapping")

    @staticmethod
    def _action_signature(action, state=None):
        normalized = dict(action)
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
            if selected is not None:
                normalized["resolved_url"] = selected["url"]
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"))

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
                normalized = {
                    "type": "OPEN",
                    "target": selected["evidence_id"],
                }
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

    def _budget_error(self, code, message):
        return self._text_observation(
            "action_error",
            {"ok": False, "error": {"code": code, "message": message}},
        )

    @staticmethod
    def _raise_on_serper_failure(result):
        if result.get("ok", False):
            return
        error = result.get("error") or {}
        code = error.get("code") if isinstance(error, dict) else None
        message = (
            error.get("message") if isinstance(error, dict) else str(error)
        )
        normalized_message = str(message or "").casefold()
        credit_exhausted = any(
            marker in normalized_message
            for marker in (
                "not enough credits",
                "insufficient credits",
                "insufficient balance",
                "credit balance",
                "credits exhausted",
            )
        )
        if code != "missing_api_key" and not credit_exhausted:
            return
        raise FatalSerperError(
            f"fatal Serper error ({code}): {message or 'unknown error'}"
        )

    @staticmethod
    def _user_image_targets(state):
        user_images = state.get("user_images") or (
            [state["user_image"]] if state.get("user_image") else []
        )
        targets = {}
        for index, image in enumerate(user_images, start=1):
            targets[f"user_image_{index}"] = image
            targets[f"question_image_{index}"] = image
            targets[image["image_id"]] = image
        if user_images:
            targets["user_image"] = user_images[0]
        return targets

    @staticmethod
    def _repair_message(action, observation):
        error = (observation or {}).get("error") or {}
        code = error.get("code", "action_failed")
        message = error.get("message", "the action failed")
        guidance = (observation or {}).get("guidance")
        recovery = (
            f" Recovery guidance: {guidance}"
            if guidance
            else " Change the tool, target, query, result, or region."
        )
        return (
            f"The previous {action['type']} action failed with {code}: {message} "
            f"Do not repeat the same failed action.{recovery} "
            "Return a different legal action."
        )

    @staticmethod
    def _image_is_covered(state, image_id):
        coverage = state.get("user_image_coverage", {}).get(image_id, {})
        return bool(
            coverage.get("attached_calls", 0)
            or coverage.get("crop_calls", 0)
            or coverage.get("visual_search_calls", 0)
        )

    @staticmethod
    def _mark_image_coverage(state, image_id, field):
        coverage = state.get("user_image_coverage", {}).get(image_id)
        if coverage is not None:
            coverage[field] = coverage.get(field, 0) + 1

    @staticmethod
    def _uncovered_user_images(state):
        user_images = state.get("user_images") or []
        return [
            f"user_image_{index}"
            for index, image in enumerate(user_images, start=1)
            if not BasePipeline._image_is_covered(state, image["image_id"])
        ]

    def _step_with_retry(self, *args, **kwargs):
        last_error = None
        for attempt in range(1, self.step_retry_attempts + 1):
            try:
                return self.agent.step(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.step_retry_attempts:
                    time.sleep(min(60.0, self.retry_backoff_seconds * attempt))
        raise last_error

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
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _next_evidence_id(state, kind):
        number = state["next_evidence_number"]
        state["next_evidence_number"] += 1
        return f"{kind}_{number:04d}"

    def _store_search_evidence(self, state, result, observation_type):
        search_id = self._next_evidence_id(state, "search")
        stored_results = []
        for index, item in enumerate(result.get("results") or []):
            child = deepcopy(item)
            child_id = f"{search_id}/result_{index:02d}"
            child["evidence_id"] = child_id
            child["rank"] = index
            child.pop("result_id", None)
            state["evidence_store"][child_id] = {
                "evidence_id": child_id,
                "type": "search_result",
                "parent_id": search_id,
                **deepcopy(child),
            }
            stored_results.append(child)
        stored = {
            **deepcopy(result),
            "evidence_id": search_id,
            "results": stored_results,
        }
        state["evidence_store"][search_id] = {
            "evidence_id": search_id,
            "type": "search_results",
            "observation_type": observation_type,
            **deepcopy(stored),
        }
        state["current_search_results"] = deepcopy(stored_results)
        state["search_history"].append(deepcopy(stored))
        return self._text_observation(observation_type, stored)

    @staticmethod
    def _evidence_refs(observation):
        refs = []
        if not isinstance(observation, dict):
            return refs
        if observation.get("evidence_id"):
            refs.append(observation["evidence_id"])
        refs.extend(observation.get("image_ids") or [])
        return refs

    @classmethod
    def _compact_record(cls, step, action, observation):
        record = {"step": step, "action": deepcopy(action)}
        if observation.get("ok", True):
            record["result"] = {
                "status": "success",
                "observation_type": observation.get("observation_type"),
                "evidence_ids": cls._evidence_refs(observation),
            }
            if "count" in observation:
                record["result"]["count"] = observation["count"]
            elif isinstance(observation.get("results"), list):
                record["result"]["count"] = len(observation["results"])
        else:
            error = observation.get("error") or {}
            record["result"] = {
                "status": "error",
                "error_code": error.get("code", "action_failed"),
            }
        return record

    @staticmethod
    def _apply_note_updates(state, updates):
        notes = deepcopy(state["notes"])
        evidence_store = state["evidence_store"]
        for update in updates:
            note_id = update["id"]
            if update["op"] == "delete":
                if note_id not in notes:
                    raise ValueError(f"cannot delete unknown note {note_id!r}")
                del notes[note_id]
                continue
            missing = [
                evidence_id
                for evidence_id in update["evidence_ids"]
                if evidence_id not in evidence_store
            ]
            if missing:
                raise ValueError(
                    f"note {note_id!r} references unknown evidence IDs: {missing}"
                )
            if update["op"] == "add" and note_id in notes:
                raise ValueError(
                    f"note {note_id!r} already exists; use update"
                )
            if update["op"] == "update" and note_id not in notes:
                raise ValueError(f"cannot update unknown note {note_id!r}")
            if update["op"] == "add" and len(notes) >= config.NOTE_MAX_COUNT:
                raise ValueError(
                    "note limit reached; update or delete an existing note"
                )
            notes[note_id] = {
                "id": note_id,
                "text": update["text"],
                "evidence_ids": list(update["evidence_ids"]),
                "status": update["status"],
            }
        total_characters = sum(
            len(note.get("text", "")) for note in notes.values()
        )
        if total_characters > config.NOTE_TOTAL_CHARACTERS:
            raise ValueError(
                "total note text cannot exceed "
                f"{config.NOTE_TOTAL_CHARACTERS} characters"
            )
        state["notes"] = notes

    @staticmethod
    def _resolve_source_urls(state, values):
        resolved = []
        for value in values or []:
            if not isinstance(value, str):
                continue
            candidate = value.strip()
            evidence = state["evidence_store"].get(candidate)
            if evidence is not None:
                candidate = str(evidence.get("url") or "").strip()
            parsed = urlparse(candidate)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                continue
            if candidate not in resolved:
                resolved.append(candidate)
        return resolved

    @staticmethod
    def _read_evidence(state, evidence_id):
        evidence = state["evidence_store"].get(evidence_id)
        if evidence is None:
            return {
                "observation_type": "action_error",
                "ok": False,
                "error": {
                    "code": "unknown_evidence_id",
                    "message": f"evidence_id {evidence_id!r} is not stored",
                },
            }, None
        payload = deepcopy(evidence)
        image_path = (
            payload.pop("path", None)
            if payload.get("type") in {"question_image", "image", "crop"}
            else None
        )
        state["current_visual"] = (
            {"kind": "evidence_read", "image_id": evidence_id}
            if image_path
            else None
        )
        return {
            "observation_type": "evidence_read",
            "ok": True,
            "evidence_id": evidence_id,
            "evidence": payload,
        }, image_path

    def _execute(self, action, state):
        action_type = action["type"]
        counters = state["counters"]

        if action_type == "READ":
            return self._read_evidence(state, action["evidence_id"])

        if action_type == "SEARCH":
            counters["search"] += 1
            result = self.search_engine.search(
                action["query"], top_k=self.top_k
            )
            self._raise_on_serper_failure(result)
            if result.get("ok"):
                state["current_page"] = None
                state["current_visual"] = None
                return self._store_search_evidence(
                    state, result, "search_results"
                ), None
            return self._text_observation("tool_error", result), None

        if action_type == "IMAGE_SEARCH":
            counters["image_search"] += 1
            result = self.search_engine.image_search(
                action["query"], top_k=self.top_k
            )
            self._raise_on_serper_failure(result)
            if result.get("ok"):
                state["current_page"] = None
                state["current_visual"] = None
                return self._store_search_evidence(
                    state, result, "image_search_results"
                ), None
            return self._text_observation("tool_error", result), None

        if action_type == "VISUAL_SEARCH":
            crop = state["crops"].get(action["image"])
            if crop is None:
                user_image_targets = self._user_image_targets(state)
                if action["image"] in user_image_targets:
                    image = user_image_targets[action["image"]]
                    full_region = {
                        "x1": 0.0,
                        "y1": 0.0,
                        "x2": 1.0,
                        "y2": 1.0,
                    }
                    crop = next(
                        (
                            existing
                            for existing in state["crops"].values()
                            if existing.get("source_image_id")
                            == image["image_id"]
                            and existing.get(
                                "parent_image_id", image["image_id"]
                            )
                            == image["image_id"]
                            and existing.get("region") == full_region
                        ),
                        None,
                    )
                    if crop is None:
                        try:
                            crop = create_crop(
                                image["path"], image["image_id"], full_region
                            )
                        except BrowserError as exc:
                            return self._text_observation(
                                "tool_error",
                                {"ok": False, "error": exc.to_dict()},
                            ), None
                        internal_crop_id = crop["crop_id"]
                        crop_id = self._next_evidence_id(state, "crop")
                        crop["internal_crop_id"] = internal_crop_id
                        crop["crop_id"] = crop_id
                        counters["crop"] += 1
                        crop["parent_image_id"] = image["image_id"]
                        crop["source_page"] = None
                        state["crops"][crop["crop_id"]] = deepcopy(crop)
                        state["evidence_store"][crop_id] = {
                            "evidence_id": crop_id,
                            "type": "crop",
                            "parent_id": action["image"],
                            **deepcopy(crop),
                        }
                        state["visual_observation_history"].append(
                            {"kind": "crop", **crop}
                        )
                        self._mark_image_coverage(
                            state, image["image_id"], "crop_calls"
                        )
                elif action["image"] in state["evidence_store"] and state[
                    "evidence_store"
                ][action["image"]].get("path"):
                    image = state["evidence_store"][action["image"]]
                    full_region = {
                        "x1": 0.0,
                        "y1": 0.0,
                        "x2": 1.0,
                        "y2": 1.0,
                    }
                    try:
                        crop = create_crop(
                            image["path"], action["image"], full_region
                        )
                    except BrowserError as exc:
                        return self._text_observation(
                            "tool_error",
                            {"ok": False, "error": exc.to_dict()},
                        ), None
                    internal_crop_id = crop["crop_id"]
                    crop_id = self._next_evidence_id(state, "crop")
                    crop["internal_crop_id"] = internal_crop_id
                    crop["crop_id"] = crop_id
                    crop["parent_image_id"] = action["image"]
                    crop["source_page"] = image.get("parent_id")
                    state["crops"][crop_id] = deepcopy(crop)
                    state["evidence_store"][crop_id] = {
                        "evidence_id": crop_id,
                        "type": "crop",
                        "parent_id": action["image"],
                        **deepcopy(crop),
                    }
                    state["visual_observation_history"].append(
                        {"kind": "crop", **crop}
                    )
                    counters["crop"] += 1
                else:
                    return self._budget_error(
                        "unknown_crop_id",
                        f"crop_id {action['image']!r} is not registered. Use a "
                        "user image ID for automatic full-image Lens search, or "
                        "first call CROP and use its returned crop_id.",
                    ), None
            self._mark_image_coverage(
                state, crop.get("source_image_id"), "visual_search_calls"
            )
            counters["visual_search"] += 1
            result = self.search_engine.visual_search(
                image_path=crop["path"],
                image_id=crop["crop_id"],
                image_sha256=crop["sha256"],
                top_k=self.top_k,
            )
            self._raise_on_serper_failure(result)
            if result.get("ok"):
                crop["public_url"] = result.get("public_url")
                state["current_page"] = None
                state["current_visual"] = None
                result = {
                    **result,
                    "searched_crop_id": crop["crop_id"],
                    "source_image_id": crop.get("source_image_id"),
                    "guidance": (
                        "These are visual-match candidates. Examine the top "
                        "titles and domains for identity clues, then verify the "
                        "most specific candidate with a targeted query or OPEN."
                    ),
                }
                return self._store_search_evidence(
                    state, result, "visual_search_results"
                ), None
            return self._text_observation("tool_error", result), None

        if action_type == "OPEN":
            target = action.get("target")
            if target:
                selected = state["evidence_store"].get(target)
                if selected and selected.get("type") != "search_result":
                    selected = None
            else:
                selected = next(
                    (
                        result
                        for result in state["current_search_results"]
                        if result.get("rank") == action["result_id"]
                    ),
                    None,
                )
            if selected is None:
                return self._budget_error(
                    "unknown_result_id",
                    f"OPEN target {target or action.get('result_id')!r} is not a "
                    "stored search result",
                ), None
            counters["open"] += 1
            page_id = self._next_evidence_id(state, "page")
            state["current_page"] = None
            state["current_visual"] = None
            try:
                result = self.browser.open(selected["url"], page_id)
            except BrowserError as exc:
                source = (
                    selected.get("domain")
                    or urlparse(selected["url"]).netloc
                    or selected["url"]
                ).casefold()
                failed_sources = state.setdefault("failed_open_sources", {})
                if source not in failed_sources:
                    counters["page_failures"] += 1
                failed_sources[source] = failed_sources.get(source, 0) + 1
                return self._text_observation(
                    "tool_error",
                    {
                        "ok": False,
                        "error": exc.to_dict(),
                        "guidance": (
                            f"OPEN failed for source {source!r}. Choose a result "
                            "from a different domain or use a different retrieval "
                            "tool; retrying the same source does not add evidence."
                        ),
                    },
                ), None
            counters["page_failures"] = 0
            state["failed_open_sources"] = {}
            state["current_page"] = deepcopy(result["metadata"])
            model_paths = result.get("model_screenshot_paths") or [
                result["screenshot_path"]
            ]
            image_ids = [
                f"image_{page_id.split('_', 1)[1]}_{index:02d}"
                for index in range(len(model_paths))
            ]
            for image_id, path in zip(image_ids, model_paths):
                state["evidence_store"][image_id] = {
                    "evidence_id": image_id,
                    "type": "image",
                    "parent_id": page_id,
                    "source_id": selected["evidence_id"],
                    "url": selected["url"],
                    "path": path,
                }
            state["evidence_store"][page_id] = {
                "evidence_id": page_id,
                "type": "page",
                "source_id": selected["evidence_id"],
                "url": selected["url"],
                "title": result["metadata"].get("title"),
                "image_ids": image_ids,
                "metadata": deepcopy(result["metadata"]),
            }
            state["current_visual"] = {
                "kind": "fullpage_tiles",
                "image_id": page_id,
                "tile_count": len(model_paths),
            }
            state["page_history"].append(deepcopy(result["metadata"]))
            state["visual_observation_history"].append(
                {
                    "kind": state["current_visual"]["kind"],
                    "page_id": page_id,
                    "screenshot_id": result["metadata"]["screenshot_id"],
                    "path": result["screenshot_path"],
                    "model_paths": model_paths,
                }
            )
            observation = self._text_observation(
                "page_visual",
                {
                    "ok": True,
                    "evidence_id": page_id,
                    "image_ids": image_ids,
                    "metadata": result["metadata"],
                    "latency_ms": result.get("latency_ms"),
                },
            )
            return observation, model_paths

        if action_type == "CROP":
            target = action["target"]
            user_image_targets = self._user_image_targets(state)
            if target in user_image_targets:
                source = user_image_targets[target]
                source_page = None
            elif target == "current_screenshot":
                if state["current_page"] is None:
                    source = None
                else:
                    source = {
                        "path": getattr(
                            self.browser, "current_screenshot_path", None
                        ),
                        "image_id": state["current_page"]["screenshot_id"],
                    }
                source_page = (
                    state["current_page"]["page_id"]
                    if state["current_page"]
                    else None
                )
            else:
                source = state["crops"].get(target)
                if source is None:
                    source = state["evidence_store"].get(target)
                source_page = source.get("source_page") if source else None
            if not source or not source.get("path"):
                return self._budget_error(
                    "unknown_crop_target",
                    f"CROP target {target!r} is not available",
                ), None
            source_image_id = (
                source.get("source_image_id")
                or source.get("image_id")
                or source.get("crop_id")
                or target
            )
            parent_image_id = (
                source.get("crop_id") or source.get("image_id") or target
            )
            duplicate = None
            duplicate_iou = 0.0
            for existing_crop in state["crops"].values():
                existing_parent = existing_crop.get(
                    "parent_image_id", existing_crop.get("source_image_id")
                )
                if existing_parent != parent_image_id:
                    continue
                overlap = self._region_iou(
                    existing_crop["region"], action["region"]
                )
                if overlap >= config.DUPLICATE_CROP_IOU_THRESHOLD:
                    duplicate = existing_crop
                    duplicate_iou = overlap
                    break
            if duplicate is not None:
                used_regions = [
                    crop["region"]
                    for crop in state["crops"].values()
                    if crop.get("parent_image_id", crop.get("source_image_id"))
                    == parent_image_id
                ]
                duplicate_id = duplicate["crop_id"]
                observation = self._budget_error(
                    "duplicate_crop",
                    "This target and substantially overlapping region already "
                    f"exists as {duplicate_id!r} (IoU={duplicate_iou:.3f}). "
                    f"Previously used regions relative to this target: {used_regions}. "
                    f'Use READ with evidence_id="{duplicate_id}" to inspect it. '
                    "Do not assume it is attached after this failed action.",
                )
                observation["existing_evidence_id"] = duplicate_id
                observation["guidance"] = (
                    f'Use READ with evidence_id="{duplicate_id}" to inspect the '
                    "existing crop, or choose a genuinely different region."
                )
                return observation, None
            try:
                crop = create_crop(
                    source["path"],
                    source_image_id,
                    action["region"],
                )
            except BrowserError as exc:
                return self._text_observation(
                    "tool_error", {"ok": False, "error": exc.to_dict()}
                ), None
            internal_crop_id = crop["crop_id"]
            crop_id = self._next_evidence_id(state, "crop")
            crop["internal_crop_id"] = internal_crop_id
            crop["crop_id"] = crop_id
            counters["crop"] += 1
            self._mark_image_coverage(state, source_image_id, "crop_calls")
            crop["parent_image_id"] = parent_image_id
            crop["source_page"] = source_page
            state["crops"][crop["crop_id"]] = deepcopy(crop)
            state["evidence_store"][crop_id] = {
                "evidence_id": crop_id,
                "type": "crop",
                "parent_id": target,
                "source_page": source_page,
                **deepcopy(crop),
            }
            state["current_visual"] = {
                "kind": "crop",
                "image_id": crop["crop_id"],
                "source_image_id": crop["source_image_id"],
            }
            state["visual_observation_history"].append(
                {
                    "kind": "crop",
                    **crop,
                }
            )
            observation = self._text_observation(
                "crop_created",
                {
                    "ok": True,
                    "evidence_id": crop_id,
                    "crop_id": crop["crop_id"],
                    "source_image_id": crop["source_image_id"],
                    "region": crop["region"],
                    "effective_region": crop["effective_region"],
                    "output_size": crop["output_size"],
                    "sha256": crop["sha256"],
                },
            )
            return observation, crop["path"]

        if action_type == "BACK":
            if not state["search_history"]:
                return self._budget_error(
                    "no_search_results", "BACK requires a previous SEARCH"
                ), None
            if (
                state["current_page"] is None
                and state["current_visual"] is None
            ):
                return self._budget_error(
                    "already_at_search_results",
                    "BACK cannot change the state because the latest search "
                    "results are already active. Choose a result, a new action, "
                    "or FINISH.",
                ), None
            state["current_page"] = None
            state["current_visual"] = None
            latest = deepcopy(state["search_history"][-1])
            state["current_search_results"] = deepcopy(latest["results"])
            return self._text_observation("search_results", latest), None

        return None, None

    def _recorder(self, question, user_images=None):
        model_name = getattr(
            getattr(self.agent, "llm", None), "model_name", "test-agent"
        )
        browser_config = getattr(
            self.browser, "browser_config", config.browser_fingerprint
        )
        return TrajectoryRecorder(
            question=question,
            model_name=model_name,
            system_prompt=SYSTEM_PROMPT,
            sampling={"temperature": 0.0, "max_tokens": self.agent.max_tokens},
            budgets={
                "step_unit": "model_turn",
                "max_model_turns": self.max_steps,
                "max_total_steps": self.max_steps,
                "max_consecutive_invalid_actions": config.MAX_CONSECUTIVE_INVALID_ACTIONS,
                "max_distinct_page_failures": config.MAX_CONSECUTIVE_PAGE_FAILURES,
                "require_retrieval_before_finish": (
                    config.REQUIRE_RETRIEVAL_BEFORE_FINISH
                ),
                "require_multi_image_coverage": False,
                "trajectory_timeout_seconds": config.TRAJECTORY_TIMEOUT_SECONDS,
            },
            browser_config=browser_config,
            user_images=user_images or [],
        )

    def run(self, question, user_img=None, source="web", record=True):
        if source != "web":
            raise ValueError("MMSeeker supports Web retrieval only")

        user_images = prepare_user_images(user_img)
        state = self._initial_state(question, user_images=user_images)
        self.last_trajectory_path = None
        recorder = (
            self._recorder(question, user_images=user_images)
            if record and config.SAVE_TRAJECTORY
            else None
        )
        started = time.monotonic()
        current_image = None
        termination_reason = None
        answer = None
        source_urls = []
        pending_repair_error = None
        consecutive_parse_invalid = 0
        consecutive_policy_rejections = 0
        try:
            for step in range(1, self.max_steps + 1):
                if (
                    time.monotonic() - started
                    >= config.TRAJECTORY_TIMEOUT_SECONDS
                ):
                    termination_reason = "trajectory_timeout"
                    break

                state["step"] = step
                call_started = time.monotonic()
                raw_outputs = []
                model_thoughts = []
                validation_errors = []
                attached_user_images = self._model_user_inputs(state)
                for attached_image in attached_user_images:
                    self._mark_image_coverage(
                        state,
                        attached_image["image_id"],
                        "attached_calls",
                    )
                agent_user_image = self._agent_image_argument(
                    attached_user_images
                )
                model_metadata = self._model_metadata(
                    state, attached_user_images=attached_user_images
                )
                raw, thought, note_updates, action, parse_error = (
                    self._step_with_retry(
                        question,
                        deepcopy(state["textual_history"]),
                        model_metadata,
                        notes=deepcopy(state["notes"]),
                        active_observation=deepcopy(
                            state["active_observation"]
                        ),
                        active_image_ids=self._active_image_ids(
                            state, current_image
                        ),
                        user_image=agent_user_image,
                        current_image=current_image,
                        recovery_error=pending_repair_error,
                    )
                )
                raw_outputs.append(raw)
                model_thoughts.append(thought)
                if action is not None:
                    try:
                        self._apply_note_updates(state, note_updates)
                    except ValueError as exc:
                        parse_error = f"note_updates invalid: {exc}"
                        note_updates = []
                if (
                    action is not None
                    and parse_error
                    and parse_error.startswith("note_updates invalid:")
                ):
                    original_action = deepcopy(action)
                    validation_errors.append(
                        {
                            "attempt": 1,
                            "scope": "note_updates",
                            "message": parse_error,
                        }
                    )
                    (
                        repaired_raw,
                        repaired_thought,
                        repaired_note_updates,
                        repaired_action,
                        repair_error,
                    ) = self._step_with_retry(
                        question,
                        deepcopy(state["textual_history"]),
                        model_metadata,
                        notes=deepcopy(state["notes"]),
                        active_observation=deepcopy(
                            state["active_observation"]
                        ),
                        active_image_ids=self._active_image_ids(
                            state, current_image
                        ),
                        user_image=agent_user_image,
                        current_image=current_image,
                        repair_error=(
                            f"{parse_error}. The action that must remain unchanged is "
                            f"{json.dumps(original_action, ensure_ascii=False)}"
                        ),
                    )
                    raw_outputs.append(repaired_raw)
                    model_thoughts.append(repaired_thought)
                    if repaired_action != original_action:
                        validation_errors.append(
                            {
                                "attempt": 2,
                                "scope": "action",
                                "message": (
                                    "repair changed the action; ignored repaired action"
                                ),
                            }
                        )
                    if repair_error:
                        validation_errors.append(
                            {
                                "attempt": 2,
                                "scope": "note_updates",
                                "message": repair_error,
                            }
                        )
                        note_updates = []
                    else:
                        try:
                            self._apply_note_updates(
                                state, repaired_note_updates
                            )
                            note_updates = repaired_note_updates
                        except ValueError as exc:
                            validation_errors.append(
                                {
                                    "attempt": 2,
                                    "scope": "note_updates",
                                    "message": str(exc),
                                }
                            )
                            note_updates = []
                    action = original_action
                    thought = repaired_thought
                    parse_error = None
                elif action is None:
                    validation_errors.append(
                        {
                            "attempt": 1,
                            "scope": "output",
                            "message": parse_error or "invalid model output",
                        }
                    )
                    (
                        repaired_raw,
                        thought,
                        note_updates,
                        action,
                        repair_error,
                    ) = self._step_with_retry(
                        question,
                        deepcopy(state["textual_history"]),
                        model_metadata,
                        notes=deepcopy(state["notes"]),
                        active_observation=deepcopy(
                            state["active_observation"]
                        ),
                        active_image_ids=self._active_image_ids(
                            state, current_image
                        ),
                        user_image=agent_user_image,
                        current_image=current_image,
                        repair_error=parse_error,
                    )
                    raw_outputs.append(repaired_raw)
                    model_thoughts.append(thought)
                    parse_error = repair_error
                    if action is not None:
                        try:
                            self._apply_note_updates(state, note_updates)
                        except ValueError as exc:
                            parse_error = f"note_updates invalid: {exc}"
                            action = None
                    if parse_error:
                        validation_errors.append(
                            {
                                "attempt": 2,
                                "scope": "output",
                                "message": parse_error,
                            }
                        )

                if action is None:
                    state["counters"]["invalid"] += 1
                    state["counters"]["parse_invalid"] += 1
                    consecutive_parse_invalid += 1
                    observation = self._budget_error(
                        "invalid_action", parse_error or "invalid model action"
                    )
                    state["active_observation"] = deepcopy(observation)
                    state["textual_history"].append(
                        self._history_entry(step, None, observation)
                    )
                    if recorder:
                        recorder.record_step(
                            step,
                            raw_outputs,
                            None,
                            observation,
                            (time.monotonic() - call_started) * 1000,
                            model_images=self._model_images(
                                attached_user_images, current_image
                            ),
                            error=observation["error"],
                            model_thoughts=model_thoughts,
                            note_updates=note_updates,
                            model_input=deepcopy(self.agent.last_model_input),
                            model_inputs=deepcopy(
                                self.agent.last_model_inputs
                            ),
                            validation_errors=deepcopy(validation_errors),
                        )
                    if state["current_page"] is None:
                        current_image = None
                    if (
                        consecutive_parse_invalid
                        >= config.MAX_CONSECUTIVE_INVALID_ACTIONS
                    ):
                        termination_reason = "consecutive_parse_invalid"
                        break
                    continue

                consecutive_parse_invalid = 0
                pending_repair_error = None

                action = self._canonicalize_action(action, state)
                state["action_history"].append(deepcopy(action))
                if action["type"] == "FINISH":
                    if (
                        config.REQUIRE_RETRIEVAL_BEFORE_FINISH
                        and not state["search_history"]
                    ):
                        observation = self._budget_error(
                            "retrieval_required_before_finish",
                            "FINISH is unavailable until at least one SEARCH, "
                            "IMAGE_SEARCH, or VISUAL_SEARCH succeeds.",
                        )
                        state["active_observation"] = deepcopy(observation)
                        state["textual_history"].append(
                            self._history_entry(step, action, observation)
                        )
                        state["counters"]["policy_rejection"] += 1
                        consecutive_policy_rejections += 1
                        pending_repair_error = self._repair_message(
                            action, observation
                        )
                        if recorder:
                            recorder.record_step(
                                step,
                                raw_outputs,
                                action,
                                observation,
                                (time.monotonic() - call_started) * 1000,
                                model_images=self._model_images(
                                    attached_user_images, current_image
                                ),
                                error=observation["error"],
                                model_thoughts=model_thoughts,
                                note_updates=note_updates,
                                model_input=deepcopy(
                                    self.agent.last_model_input
                                ),
                                model_inputs=deepcopy(
                                    self.agent.last_model_inputs
                                ),
                                validation_errors=deepcopy(validation_errors),
                            )
                        if (
                            consecutive_policy_rejections
                            >= config.MAX_CONSECUTIVE_INVALID_ACTIONS
                        ):
                            termination_reason = (
                                "consecutive_policy_rejections"
                            )
                            break
                        continue
                    consecutive_policy_rejections = 0
                    answer = action["answer"]
                    source_urls = self._resolve_source_urls(
                        state, action.get("source_urls", [])
                    )
                    termination_reason = "model_finish"
                    if recorder:
                        recorder.record_step(
                            step,
                            raw_outputs,
                            action,
                            {"observation_type": "finish", "ok": True},
                            (time.monotonic() - call_started) * 1000,
                            model_images=self._model_images(
                                attached_user_images, current_image
                            ),
                            model_thoughts=model_thoughts,
                            note_updates=note_updates,
                            model_input=deepcopy(self.agent.last_model_input),
                            model_inputs=deepcopy(
                                self.agent.last_model_inputs
                            ),
                            validation_errors=deepcopy(validation_errors),
                        )
                    break

                action_signature = self._action_signature(action, state)
                if action_signature in state["failed_action_signatures"]:
                    previous_failure = state["failed_action_signatures"][
                        action_signature
                    ]
                    observation = self._budget_error(
                        "repeated_failed_action",
                        "This exact action already failed at step "
                        f"{previous_failure['step']}. Choose a different tool, "
                        "target, query, result, or region.",
                    )
                    observation["guidance"] = (
                        "The failed action is blocked. Use a different tool or "
                        "change the action's evidence source."
                    )
                    next_image = None
                elif (
                    action["type"]
                    in {"SEARCH", "IMAGE_SEARCH", "VISUAL_SEARCH"}
                    and action_signature
                    in state["successful_action_signatures"]
                ):
                    previous = state["successful_action_signatures"][
                        action_signature
                    ]
                    evidence_ids = previous.get("evidence_ids") or []
                    read_guidance = (
                        f'Use READ with evidence_id="{evidence_ids[0]}" to '
                        "restore the original observation."
                        if evidence_ids
                        else "Choose a different query, image, region, or tool."
                    )
                    observation = self._budget_error(
                        "repeated_successful_action",
                        "This idempotent action already succeeded at step "
                        f"{previous['step']} and would return no new evidence. "
                        f"{read_guidance}",
                    )
                    observation["existing_evidence_ids"] = evidence_ids
                    observation["guidance"] = read_guidance
                    next_image = None
                else:
                    observation, next_image = self._execute(action, state)
                if next_image is None and state["current_visual"] is not None:
                    next_image = current_image
                if not observation.get("ok", True):
                    observation["retained_image_ids"] = self._active_image_ids(
                        state, next_image
                    )
                history_entry = self._history_entry(step, action, observation)
                state["active_observation"] = deepcopy(observation)
                state["textual_history"].append(history_entry)
                if not observation.get("ok", True):
                    error = observation.get("error") or {}
                    error_code = (
                        error.get("code") if isinstance(error, dict) else None
                    )
                    if error_code in DUPLICATE_ACTION_CODES:
                        state["counters"]["duplicate_action"] += 1
                    elif observation.get("observation_type") == "tool_error":
                        state["counters"]["tool_failure"] += 1
                    else:
                        state["counters"]["policy_rejection"] += 1
                    pending_repair_error = self._repair_message(
                        action, observation
                    )
                    state["failed_action_signatures"][action_signature] = {
                        "step": step,
                        "code": error_code or "action_failed",
                    }
                else:
                    consecutive_policy_rejections = 0
                    if action["type"] in {
                        "SEARCH",
                        "IMAGE_SEARCH",
                        "VISUAL_SEARCH",
                    }:
                        state["successful_action_signatures"][
                            action_signature
                        ] = {
                            "step": step,
                            "type": action["type"],
                            "evidence_ids": self._evidence_refs(observation),
                        }
                if recorder:
                    error = None
                    if observation and not observation.get("ok", True):
                        error = observation.get("error")
                    recorder.record_step(
                        step,
                        raw_outputs,
                        action,
                        observation,
                        (time.monotonic() - call_started) * 1000,
                        model_images=self._model_images(
                            attached_user_images, current_image
                        ),
                        observation_image=next_image,
                        error=error,
                        model_thoughts=model_thoughts,
                        note_updates=note_updates,
                        model_input=deepcopy(self.agent.last_model_input),
                        model_inputs=deepcopy(self.agent.last_model_inputs),
                        validation_errors=deepcopy(validation_errors),
                    )
                current_image = next_image
            else:
                termination_reason = "max_total_steps"

            if answer is None:
                attached_user_images = self._model_user_inputs(
                    state, force_all=True
                )
                agent_user_image = self._agent_image_argument(
                    attached_user_images
                )
                model_metadata = self._model_metadata(
                    state, attached_user_images=attached_user_images
                )
                (
                    raw,
                    forced_thought,
                    _,
                    forced_action,
                    error,
                ) = self._step_with_retry(
                    question,
                    deepcopy(state["textual_history"]),
                    model_metadata,
                    notes=deepcopy(state["notes"]),
                    active_observation=deepcopy(state["active_observation"]),
                    active_image_ids=self._active_image_ids(
                        state, current_image
                    ),
                    user_image=agent_user_image,
                    current_image=current_image,
                    force_finish=True,
                )
                forced_raw_outputs = [raw]
                forced_thoughts = [forced_thought]
                if not forced_action or forced_action["type"] != "FINISH":
                    forced_error = (
                        error
                        if forced_action is None
                        else f"forced finish returned {forced_action['type']}; FINISH is required"
                    )
                    (
                        repaired_raw,
                        forced_thought,
                        _,
                        forced_action,
                        error,
                    ) = self._step_with_retry(
                        question,
                        deepcopy(state["textual_history"]),
                        model_metadata,
                        notes=deepcopy(state["notes"]),
                        active_observation=deepcopy(
                            state["active_observation"]
                        ),
                        active_image_ids=self._active_image_ids(
                            state, current_image
                        ),
                        user_image=agent_user_image,
                        current_image=current_image,
                        repair_error=forced_error,
                        force_finish=True,
                    )
                    forced_raw_outputs.append(repaired_raw)
                    forced_thoughts.append(forced_thought)
                forced_step = state["step"] + 1
                forced_ok = bool(
                    forced_action and forced_action["type"] == "FINISH"
                )
                if forced_ok:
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
                        forced_step,
                        forced_raw_outputs,
                        forced_action,
                        {"observation_type": "forced_finish", "ok": forced_ok},
                        0,
                        model_images=self._model_images(
                            attached_user_images, current_image
                        ),
                        error={
                            "code": "forced_finish_failed",
                            "message": error
                            or "model did not return a FINISH action after repair",
                        }
                        if not forced_ok
                        else None,
                        model_thoughts=forced_thoughts,
                        model_input=deepcopy(self.agent.last_model_input),
                        model_inputs=deepcopy(self.agent.last_model_inputs),
                    )
        finally:
            self.browser.close()

        state["final_answer"] = answer
        state["source_urls"] = source_urls
        state["termination_reason"] = termination_reason
        self.last_trajectory = state
        if recorder:
            recorder.data["browser_config"] = getattr(
                self.browser, "browser_config", config.browser_fingerprint
            )
            recorder.data["inference_state"] = state
            recorder.finish(
                answer,
                termination_reason,
                state["counters"],
                source_urls=source_urls,
            )
            self.last_trajectory_path = recorder.export()
        return answer

    async def arun(self, question, user_img=None, source="web", record=True):
        """Run the synchronous pipeline without blocking an asyncio event loop."""
        return await asyncio.to_thread(
            self.run,
            question,
            user_img=user_img,
            source=source,
            record=record,
        )
