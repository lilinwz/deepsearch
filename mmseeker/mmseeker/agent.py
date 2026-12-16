"""MMSeeker agent with runtime-scoped action availability."""

from __future__ import annotations

import json
from copy import deepcopy

from mmseeker.config import config
from mmseeker.parsers import ActionParser
from mmseeker.prompts import (
    BASE_SYSTEM_PROMPT,
    FORCED_FINISH_PROMPT,
    NEXT_PAGE_PROMPT,
    SYSTEM_PROMPT,
)
from mmseeker.utils.llm import LLMClient


class BaseAgent:
    """One VLM/checkpoint for planning, visual reading, query refinement, and answer."""

    def __init__(self, llm_client: LLMClient, max_tokens=2048):
        self.llm = llm_client
        self.max_tokens = max_tokens
        self.parser = ActionParser()

    @staticmethod
    def _truncate(value):
        if not isinstance(value, str):
            return value
        limit = config.MODEL_HISTORY_TEXT_LIMIT
        return value if len(value) <= limit else value[:limit] + "…"

    @classmethod
    def _compact_observation(cls, observation):
        if not isinstance(observation, dict):
            return observation
        compact = {
            key: observation[key]
            for key in (
                "observation_type",
                "ok",
                "error",
                "evidence_id",
                "image_ids",
                "crop_id",
                "source_image_id",
                "region",
                "effective_region",
                "output_size",
                "searched_crop_id",
                "retained_image_ids",
                "existing_evidence_id",
                "existing_evidence_ids",
                "changed",
                "reused",
                "recovered_mode",
            )
            if key in observation
        }
        for key in (
            "query",
            "message",
            "guidance",
            "title",
            "snippet",
            "url",
            "domain",
        ):
            if key in observation:
                compact[key] = cls._truncate(observation[key])
        if observation.get("metadata"):
            metadata = observation["metadata"]
            compact["metadata"] = {
                key: metadata[key]
                for key in (
                    "page_id",
                    "url",
                    "title",
                    "scroll_position",
                    "at_top",
                    "at_bottom",
                    "screenshot_id",
                )
                if key in metadata
            }
        if observation.get("results"):
            compact["results"] = [
                {
                    key: cls._truncate(result[key])
                    for key in (
                        "evidence_id",
                        "result_id",
                        "rank",
                        "title",
                        "snippet",
                        "url",
                        "domain",
                        "image_url",
                    )
                    if key in result
                }
                for result in observation["results"][
                    : config.MODEL_HISTORY_RESULT_ITEMS
                ]
            ]
            compact["result_count"] = len(observation["results"])
        if observation.get("evidence"):
            compact["evidence"] = cls._compact_observation(
                observation["evidence"]
            )
        return compact

    @classmethod
    def compact_history(cls, textual_history):
        recent_count = max(0, config.MODEL_HISTORY_RECENT_STEPS)

        def without_thought(entry):
            if not isinstance(entry, dict):
                return entry
            entry = dict(entry)
            entry.pop("thought", None)
            return entry

        if len(textual_history) <= recent_count:
            return [without_thought(entry) for entry in textual_history]
        boundary = len(textual_history) - recent_count
        older = []
        for entry in textual_history[:boundary]:
            if not isinstance(entry, dict) or "action" not in entry:
                older.append(cls._compact_observation(entry))
                continue
            action = dict(entry.get("action") or {})
            compacted_entry = {
                "step": entry.get("step"),
                "action": action,
                "observation": cls._compact_observation(
                    entry.get("observation") or {}
                ),
            }
            older.append(compacted_entry)
        return [
            {
                "observation_type": "history_compaction",
                "compacted_steps": boundary,
                "entries": older,
            },
            *[without_thought(entry) for entry in textual_history[boundary:]],
        ]

    def step(
        self,
        question,
        textual_history,
        environment_metadata,
        notes=None,
        active_observation=None,
        active_image_ids=None,
        user_image=None,
        current_image=None,
        repair_error=None,
        recovery_error=None,
        force_finish=False,
    ):
        model_history = deepcopy(textual_history)
        history = (
            json.dumps(
                model_history, ensure_ascii=False, separators=(",", ":")
            )
            if model_history
            else "[]"
        )
        current_notes = json.dumps(
            list((notes or {}).values()), ensure_ascii=False, indent=2
        )
        active = json.dumps(
            active_observation or {}, ensure_ascii=False, indent=2
        )
        metadata = json.dumps(
            environment_metadata, ensure_ascii=False, indent=2
        )
        if repair_error and repair_error.startswith("note_updates invalid:"):
            repair = (
                f"\nYour previous note_updates were invalid: {repair_error}. "
                "Keep the previous action exactly unchanged and correct only "
                "note_updates. Use [] if no valid note update is needed."
            )
        elif repair_error:
            repair = (
                f"\nYour previous output was invalid: {repair_error}. "
                "Return a corrected output."
            )
        else:
            repair = ""
        recovery = (
            f"\n[上轮操作错误]\n{recovery_error}" if recovery_error else ""
        )
        user_prompt = (
            f"[任务]\n原始问题:\n{question}\n"
            "原始问题图片: 每轮附加在本段文本之后，标签为 question_image_N。\n\n"
            f"[当前笔记]\n{current_notes}\n\n"
            f"[历史操作]\n{history}\n\n"
            f"[最新观察]\n{active}\n\n"
            f"[剩余预算]\n{metadata}\n"
            f"{recovery}"
            f"{repair}"
        )
        system_prompt = (
            FORCED_FINISH_PROMPT if force_finish else BASE_SYSTEM_PROMPT
        )
        if isinstance(user_image, (list, tuple)):
            image_paths = list(user_image)
        elif user_image:
            image_paths = [user_image]
        else:
            image_paths = []
        question_image_count = len(image_paths)
        current_images = (
            list(current_image)
            if isinstance(current_image, (list, tuple))
            else ([current_image] if current_image else [])
        )
        active_image_ids = list(active_image_ids or [])
        if len(active_image_ids) != len(current_images):
            raise ValueError(
                "active image IDs must match active observation image paths"
            )
        attached_active_ids = []
        for current_path, evidence_id in zip(current_images, active_image_ids):
            if current_path in image_paths:
                continue
            image_paths.append(current_path)
            attached_active_ids.append(evidence_id)
        labels = [
            f"Question image {index} (label=question_image_{index})"
            for index in range(1, question_image_count + 1)
        ]
        labels.extend(
            f"Active observation image {index} (evidence_id={evidence_id})"
            for index, evidence_id in enumerate(attached_active_ids, start=1)
        )
        self.last_model_input = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "image_paths": list(image_paths),
            "image_labels": list(labels or []),
        }
        if repair_error:
            self.last_model_inputs = getattr(self, "last_model_inputs", [])
            self.last_model_inputs.append(deepcopy(self.last_model_input))
        else:
            self.last_model_inputs = [deepcopy(self.last_model_input)]
        raw = self.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_paths=image_paths or None,
            image_labels=labels or None,
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        thought, note_updates, action, error = (
            self.parser.parse_response_with_notes(raw)
        )
        return raw, thought, note_updates, action, error


class Agent(BaseAgent):
    def __init__(self, llm_client, max_tokens=2048):
        super().__init__(llm_client, max_tokens=max_tokens)
        self.parser = ActionParser()

    def step(
        self,
        question,
        textual_history,
        environment_metadata,
        notes=None,
        active_observation=None,
        active_image_ids=None,
        user_image=None,
        current_image=None,
        repair_error=None,
        recovery_error=None,
        force_finish=False,
    ):
        model_history = deepcopy(textual_history)
        if isinstance(user_image, (list, tuple)):
            image_paths = list(user_image)
        elif user_image:
            image_paths = [user_image]
        else:
            image_paths = []
        question_image_count = len(image_paths)
        if question_image_count:
            question_image_ids = ", ".join(
                f"question_image_{index}"
                for index in range(1, question_image_count + 1)
            )
            question_image_context = (
                "原始问题图片: 已附加。"
                f"可用的问题图片证据 ID: {question_image_ids}。"
                "只能对这些实际列出的 ID 使用问题图片工具。\n\n"
            )
        else:
            question_image_context = (
                "原始问题图片: 无。当前没有可用的问题图片证据 ID。"
                "不要对虚构的 question_image_N 调用视觉工具。\n\n"
            )

        history = (
            json.dumps(
                model_history, ensure_ascii=False, separators=(",", ":")
            )
            if model_history
            else "[]"
        )
        current_notes = json.dumps(
            list((notes or {}).values()), ensure_ascii=False, indent=2
        )
        active = json.dumps(
            active_observation or {}, ensure_ascii=False, indent=2
        )
        metadata = json.dumps(
            environment_metadata, ensure_ascii=False, indent=2
        )
        available_actions = list(
            environment_metadata.get("available_actions") or []
        )
        repair = (
            f"\nYour previous output was invalid: {repair_error}. "
            "Return a corrected output."
            if repair_error
            else ""
        )
        recovery = (
            f"\n[上轮操作错误]\n{recovery_error}" if recovery_error else ""
        )
        user_prompt = (
            f"[任务]\n原始问题:\n{question}\n"
            f"{question_image_context}"
            f"[当前笔记]\n{current_notes}\n\n"
            f"[历史操作]\n{history}\n\n"
            f"[最新观察]\n{active}\n\n"
            f"[当前可用操作]\n{json.dumps(available_actions)}\n\n"
            f"[剩余预算]\n{metadata}\n"
            f"{recovery}{repair}"
        )
        system_prompt = FORCED_FINISH_PROMPT if force_finish else SYSTEM_PROMPT
        if not force_finish and "NEXT_PAGE" in available_actions:
            system_prompt = f"{system_prompt}\n\n{NEXT_PAGE_PROMPT}"

        current_images = (
            list(current_image)
            if isinstance(current_image, (list, tuple))
            else ([current_image] if current_image else [])
        )
        active_image_ids = list(active_image_ids or [])
        if len(active_image_ids) != len(current_images):
            raise ValueError(
                "active image IDs must match active observation image paths"
            )
        attached_active_ids = []
        for current_path, evidence_id in zip(current_images, active_image_ids):
            if current_path in image_paths:
                continue
            image_paths.append(current_path)
            attached_active_ids.append(evidence_id)
        labels = [
            f"Question image {index} (label=question_image_{index})"
            for index in range(1, question_image_count + 1)
        ]
        labels.extend(
            f"Active observation image {index} (evidence_id={evidence_id})"
            for index, evidence_id in enumerate(attached_active_ids, start=1)
        )
        self.last_model_input = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "image_paths": list(image_paths),
            "image_labels": list(labels),
        }
        self.last_model_inputs = [deepcopy(self.last_model_input)]
        raw = self.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_paths=image_paths or None,
            image_labels=labels or None,
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        thought, note_updates, action, error = (
            self.parser.parse_response_with_notes(raw)
        )
        return raw, thought, note_updates, action, error
