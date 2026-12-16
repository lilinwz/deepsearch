"""End-to-end multimodal query generation from one grounded text query."""

from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any

from data.config import PipelineConfig, config
from data.evidence import GroundedEvidenceTools
from data.generator import StructuredGenerator
from data.prompts import (
    PATH_EXTRACTION_PROMPT,
    REWRITE_PROMPT,
    TARGET_SELECTION_PROMPT,
    VALIDATION_PROMPT,
)
from data.schema import (
    validate_rewrite,
    validate_semantic_path,
    validate_target,
)


def _required_text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"input requires non-empty {key!r}")
    return value.strip()


def normalize_query_sample(row: dict[str, Any]) -> dict[str, Any]:
    """Validate the small public input schema used by the generator."""
    if not isinstance(row, dict):
        raise ValueError("input must be a JSON object")
    if set(row) != {"id", "query", "answer", "supporting_facts"}:
        raise ValueError(
            "input must contain exactly id, query, answer, and supporting_facts"
        )
    record_id = _required_text(row, "id")
    query = _required_text(row, "query")
    answer = _required_text(row, "answer")
    facts = row["supporting_facts"]
    if not isinstance(facts, list) or not facts:
        raise ValueError("supporting_facts must be a non-empty list")
    normalized_facts = []
    for index, fact in enumerate(facts):
        if not isinstance(fact, dict) or set(fact) != {"title", "text"}:
            raise ValueError(
                f"supporting_facts[{index}] must contain exactly title and text"
            )
        normalized_facts.append(
            {
                "title": _required_text(fact, "title"),
                "text": _required_text(fact, "text"),
            }
        )
    return {
        "id": record_id,
        "question": query,
        "answer": answer,
        "supporting_facts": normalized_facts,
    }


def build_graph_input(sample: dict[str, Any]) -> dict[str, Any]:
    sources = [
        {
            "source_id": "question",
            "source_type": "question",
            "text": sample["question"],
        },
        {
            "source_id": "answer",
            "source_type": "answer",
            "text": sample["answer"],
        },
    ]
    sources.extend(
        {
            "source_id": f"fact_{index}",
            "source_type": "supporting_fact",
            "title": fact["title"],
            "text": fact["text"],
        }
        for index, fact in enumerate(sample["supporting_facts"])
    )
    return {
        "question": sample["question"],
        "answer": sample["answer"],
        "sources": sources,
    }


def _safe_identifier(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "sample"


def _validate_judgment(payload: Any) -> dict[str, Any]:
    required_checks = {
        "semantic_consistency",
        "evidence_grounding",
        "answer_uniqueness",
        "shortcut_control",
        "ambiguity_control",
        "naturalness",
        "image_role_consistency",
    }
    if not isinstance(payload, dict) or set(payload) != {
        "accepted",
        "checks",
        "reason",
    }:
        raise ValueError("validation judgment has invalid fields")
    checks = payload["checks"]
    if not isinstance(checks, dict) or set(checks) != required_checks:
        raise ValueError("validation judgment has invalid checks")
    if not all(isinstance(value, bool) for value in checks.values()):
        raise ValueError("validation checks must be booleans")
    accepted = payload["accepted"]
    if not isinstance(accepted, bool):
        raise ValueError("validation accepted must be boolean")
    if accepted != all(checks.values()):
        raise ValueError("validation accepted disagrees with its checks")
    return {
        "accepted": accepted,
        "checks": checks,
        "reason": str(payload["reason"]).strip(),
    }


class QueryGenerationPipeline:
    def __init__(
        self,
        *,
        output_root: Path | None = None,
        settings: PipelineConfig = config,
        generator: Any | None = None,
        evidence_tools: Any | None = None,
    ):
        settings.validate()
        self.settings = settings
        self.output_root = Path(output_root or settings.output_root)
        self.generator = generator or StructuredGenerator(settings)
        self.evidence_tools = evidence_tools or GroundedEvidenceTools(
            self.generator, settings
        )

    def process(self, sample: dict[str, Any]) -> dict[str, Any]:
        sample = normalize_query_sample(sample)
        asset_directory = (
            self.output_root / "assets" / _safe_identifier(sample["id"])
        )
        graph_input = build_graph_input(sample)
        semantic_path = self.generator.generate_validated_json(
            system_prompt=PATH_EXTRACTION_PROMPT,
            payload=graph_input,
            validator=lambda candidate: validate_semantic_path(
                candidate, graph_input
            ),
        )
        immutable_semantic_path = copy.deepcopy(semantic_path)
        rewrite_budget = self._rewrite_budget(sample["id"], semantic_path)

        current_question = sample["question"]
        current_answer = sample["answer"]
        evidence = []
        rewrite_history = []
        selected_targets = []
        rewritten_target_ids: set[str] = set()
        final_validation = None

        for iteration in range(1, rewrite_budget + 1):
            target = self.generator.generate_validated_json(
                system_prompt=TARGET_SELECTION_PROMPT,
                payload={
                    "declarative_statement": semantic_path[
                        "declarative_statement"
                    ],
                    "semantic_graph": semantic_path,
                    "rewritten_target_ids": sorted(rewritten_target_ids),
                    "rewrite_budget": rewrite_budget,
                    "remaining_rewrites": rewrite_budget - iteration + 1,
                },
                validator=lambda candidate: validate_target(
                    candidate, semantic_path
                ),
            )
            if target["decision"] == "stop":
                break
            if target["target_id"] in rewritten_target_ids:
                raise ValueError(
                    "generator selected an already rewritten target: "
                    f"{target['target_id']}"
                )

            acquired = self.evidence_tools.acquire(
                target,
                semantic_path,
                asset_directory,
                evidence_number=len(evidence) + 1,
            )
            candidate_evidence = [*evidence, acquired]
            candidate_targets = [*selected_targets, target]
            evidence_payload = [
                {
                    key: value
                    for key, value in item.items()
                    if key not in {"actions", "content_ref"}
                }
                for item in candidate_evidence
            ]
            replacement_payload = [
                {
                    "target": replacement_target,
                    "evidence": replacement_evidence,
                }
                for replacement_target, replacement_evidence in zip(
                    candidate_targets, evidence_payload, strict=True
                )
            ]
            image_paths = [
                item["content_ref"]
                for item in candidate_evidence
                if item["type"] in {"image", "crop"}
            ] or None
            image_labels = [
                f"Grounded evidence {item['id']}"
                for item in candidate_evidence
                if item["type"] in {"image", "crop"}
            ] or None
            visual_evidence_ids = {
                item["id"]
                for item in candidate_evidence
                if item["type"] in {"image", "crop"}
            }

            def generate_rewrite(
                previous_attempt: dict[str, Any] | None = None,
                validation_feedback: dict[str, Any] | None = None,
            ) -> dict[str, Any]:
                payload = {
                    "declarative_statement": semantic_path[
                        "declarative_statement"
                    ],
                    "semantic_graph": semantic_path,
                    "original_supporting_facts": sample["supporting_facts"],
                    "replacements": replacement_payload,
                }
                if (
                    previous_attempt is not None
                    and validation_feedback is not None
                ):
                    payload["previous_attempt"] = previous_attempt
                    payload["validation_feedback"] = validation_feedback
                    payload["retry_instruction"] = (
                        "Revise the previous attempt once to fix every failed "
                        "validation check. Return a new answer in the required schema."
                    )
                return self.generator.generate_validated_json(
                    system_prompt=REWRITE_PROMPT,
                    payload=payload,
                    image_paths=image_paths,
                    image_labels=image_labels,
                    validator=lambda candidate: validate_rewrite(
                        candidate,
                        hidden_target=target["target"],
                        visual_evidence_ids=visual_evidence_ids,
                    ),
                )

            def validate_candidate(rewrite: dict[str, Any]) -> dict[str, Any]:
                return self.generator.generate_validated_json(
                    system_prompt=VALIDATION_PROMPT,
                    payload={
                        "declarative_statement": semantic_path[
                            "declarative_statement"
                        ],
                        "semantic_graph": semantic_path,
                        "original_supporting_facts": sample[
                            "supporting_facts"
                        ],
                        "question": rewrite["rewritten_question"],
                        "answer": rewrite["answer"],
                        "user_image_ids": rewrite["user_image_ids"],
                        "other_image_ids": rewrite["other_image_ids"],
                        "replacements": replacement_payload,
                    },
                    image_paths=image_paths,
                    image_labels=image_labels,
                    validator=_validate_judgment,
                )

            rewrite = generate_rewrite()
            rewrite_attempts = [
                {
                    "attempt": 1,
                    "rewrite": rewrite,
                    "validation": None,
                }
            ]
            if rewrite["rewritten_question"] is None:
                final_validation = None
            else:
                final_validation = validate_candidate(rewrite)
                rewrite_attempts[0]["validation"] = final_validation
                if not final_validation["accepted"]:
                    rewrite = generate_rewrite(
                        previous_attempt=rewrite,
                        validation_feedback=final_validation,
                    )
                    if rewrite["rewritten_question"] is None:
                        final_validation = None
                    else:
                        final_validation = validate_candidate(rewrite)
                    rewrite_attempts.append(
                        {
                            "attempt": 2,
                            "rewrite": rewrite,
                            "validation": final_validation,
                        }
                    )
            current_answer = rewrite["answer"]
            if rewrite["rewritten_question"] is not None:
                user_image_ids = set(rewrite["user_image_ids"])
                for item in candidate_evidence:
                    if item["type"] in {"image", "crop"}:
                        item["image_role"] = (
                            "user_image"
                            if item["id"] in user_image_ids
                            else "other_image"
                        )
            history_item = {
                "iteration": iteration,
                "target": target["target"],
                "target_id": target["target_id"],
                "target_type": "entity",
                "operation": target["rewrite_type"],
                "acquisition_route": acquired["acquisition_route"],
                "original_realization": target["target"],
                "source_evidence_id": acquired["id"],
                "search_query": target["search_query"],
                "source_url": acquired["source_url"],
                "crop": acquired["crop"],
                "actions": acquired.pop("actions"),
                "validation": final_validation,
                "rewrite_attempts": rewrite_attempts,
                "rewrite_retry_count": len(rewrite_attempts) - 1,
                "user_image_ids": rewrite.get("user_image_ids", []),
                "other_image_ids": rewrite.get("other_image_ids", []),
            }
            evidence.append(acquired)
            rewrite_history.append(history_item)
            if rewrite["rewritten_question"] is None:
                return self._result(
                    sample=sample,
                    rewritten_question=None,
                    answer=None,
                    semantic_path=immutable_semantic_path,
                    evidence=evidence,
                    rewrite_history=rewrite_history,
                    status="rejected",
                    reason=rewrite["reason"],
                    validation=None,
                    rewrite_budget=rewrite_budget,
                )
            if (
                final_validation is not None
                and not final_validation["accepted"]
            ):
                return self._result(
                    sample=sample,
                    rewritten_question=rewrite["rewritten_question"],
                    answer=current_answer,
                    semantic_path=immutable_semantic_path,
                    evidence=evidence,
                    rewrite_history=rewrite_history,
                    status="rejected",
                    reason=final_validation["reason"],
                    validation=final_validation,
                    rewrite_budget=rewrite_budget,
                )
            current_question = rewrite["rewritten_question"]
            selected_targets.append(target)
            rewritten_target_ids.add(target["target_id"])

        if semantic_path != immutable_semantic_path:
            raise AssertionError("semantic path was mutated during rewriting")
        status = "accepted" if rewrite_history else "skipped"
        reason = (
            None if rewrite_history else "no useful grounded rewrite was found"
        )
        return self._result(
            sample=sample,
            rewritten_question=current_question,
            answer=current_answer,
            semantic_path=immutable_semantic_path,
            evidence=evidence,
            rewrite_history=rewrite_history,
            status=status,
            reason=reason,
            validation=final_validation,
            rewrite_budget=rewrite_budget,
        )

    def _rewrite_budget(
        self, sample_id: str, semantic_path: dict[str, Any]
    ) -> int:
        entity_count = len(semantic_path["nodes"])
        upper_bound = max(1, (entity_count + 1) // 2)
        if self.settings.max_rewrite_iterations:
            upper_bound = min(
                upper_bound, self.settings.max_rewrite_iterations
            )
        random_material = (
            f"{self.settings.random_seed}\0{sample_id}\0{entity_count}"
        ).encode()
        random_value = int.from_bytes(
            hashlib.sha256(random_material).digest()[:8], "big"
        )
        return 1 + random_value % upper_bound

    @staticmethod
    def _modality_path(evidence: list[dict[str, Any]]) -> list[str]:
        return [
            "text",
            *[
                "image" if item["type"] in {"image", "crop"} else "text"
                for item in evidence
            ],
            "text",
        ]

    @staticmethod
    def _loop_trajectory(
        rewrite_history: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        trajectory = []
        for rewrite in rewrite_history:
            turns: dict[int, list[dict[str, Any]]] = {}
            for action in rewrite["actions"]:
                loop_turn = action.get("loop_turn")
                if loop_turn is None:
                    continue
                turns.setdefault(int(loop_turn), []).append(action)
            for loop_turn in sorted(turns):
                item = {
                    "rewrite_iteration": rewrite["iteration"],
                    "loop_turn": loop_turn,
                    "actions": turns[loop_turn],
                }
                if loop_turn == 1:
                    item["target_selection"] = {
                        "target_id": rewrite["target_id"],
                        "target": rewrite["target"],
                        "target_type": rewrite["target_type"],
                        "operation": rewrite["operation"],
                        "search_query": rewrite["search_query"],
                    }
                trajectory.append(item)
        return trajectory

    def _result(
        self,
        *,
        sample: dict[str, Any],
        rewritten_question: str | None,
        answer: str | None,
        semantic_path: dict[str, Any],
        evidence: list[dict[str, Any]],
        rewrite_history: list[dict[str, Any]],
        status: str,
        reason: str | None,
        validation: dict[str, Any] | None,
        rewrite_budget: int,
    ) -> dict[str, Any]:
        return {
            "id": sample["id"],
            "status": status,
            "reason": reason,
            "original_question": sample["question"],
            "original_answer": sample["answer"],
            "rewritten_question": rewritten_question,
            "answer": answer,
            "semantic_path": semantic_path,
            "evidence": evidence,
            "evidence_count": len(evidence),
            "user_image_ids": [
                item["id"]
                for item in evidence
                if item.get("image_role") == "user_image"
            ],
            "other_image_ids": [
                item["id"]
                for item in evidence
                if item.get("image_role") == "other_image"
            ],
            "user_image_count": sum(
                item.get("image_role") == "user_image" for item in evidence
            ),
            "other_image_count": sum(
                item.get("image_role") == "other_image" for item in evidence
            ),
            "rewrite_history": rewrite_history,
            "rewrite_budget": rewrite_budget,
            "loop_trajectory": self._loop_trajectory(rewrite_history),
            "modality_path": self._modality_path(evidence),
            "validation": validation,
            "original_supporting_facts": sample["supporting_facts"],
            "source_metadata": {},
        }
