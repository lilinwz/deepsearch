"""Strict MMSeeker action parsing."""

import json
import re

from mmseeker.config import config


class ActionValidationError(ValueError):
    pass


class BaseActionParser:
    """Extract an optional pre-action thought and one strict MMSeeker action."""

    VALID_TYPES = {
        "SEARCH",
        "IMAGE_SEARCH",
        "VISUAL_SEARCH",
        "OPEN",
        "CROP",
        "READ",
        "FINISH",
    }
    ALLOWED_FIELDS = {
        "SEARCH": {"type", "query"},
        "IMAGE_SEARCH": {"type", "query"},
        "VISUAL_SEARCH": {"type", "image"},
        "OPEN": {"type", "target", "result_id"},
        "CROP": {"type", "target", "region"},
        "READ": {"type", "evidence_id"},
        "FINISH": {"type", "answer", "source_urls"},
    }
    THINK_PATTERN = re.compile(
        r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE
    )
    FORMAT_TAG_PATTERN = re.compile(
        r"</?(?:think|tool_call)\s*>?", re.IGNORECASE
    )

    @staticmethod
    def _json_objects(text):
        """Yield every decodable JSON object together with its source span."""
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char == "{":
                try:
                    value, length = decoder.raw_decode(text[index:])
                    yield index, index + length, value
                except json.JSONDecodeError:
                    continue

    @classmethod
    def _extract_action(cls, text):
        """Find one schema-valid action in a mixed model response."""
        candidates = []
        validation_errors = []
        action_shaped_errors = []
        for start, end, value in cls._json_objects(text):
            try:
                candidates.append((start, end, cls.validate(value)))
            except (ActionValidationError, TypeError) as exc:
                error = str(exc)
                validation_errors.append((start, error))
                if isinstance(value, dict) and "type" in value:
                    action_shaped_errors.append((start, error))
        if not candidates:
            errors = action_shaped_errors or validation_errors
            detail = (
                min(errors, key=lambda item: item[0])[1]
                if errors
                else "No JSON object found"
            )
            raise ActionValidationError(detail)
        if len(candidates) > 1:
            raise ActionValidationError(
                "output contains multiple legal JSON actions"
            )
        return candidates[0]

    @classmethod
    def _clean_thought(cls, text):
        """Remove common response wrappers while preserving useful model prose."""
        action_spans = []
        for start, end, value in cls._json_objects(text):
            try:
                cls.validate(value)
                action_spans.append((start, end))
            except (ActionValidationError, TypeError):
                pass
        for start, end in reversed(action_spans):
            text = text[:start] + text[end:]
        text = cls.FORMAT_TAG_PATTERN.sub("", text)
        text = re.sub(
            r"^\s*(?:think|thought|reasoning)\s*:\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\s*(?:action)\s*:\s*$", "", text, flags=re.IGNORECASE)
        text = re.sub(r"```(?:json)?\s*$", "", text, flags=re.IGNORECASE)
        return text.strip() or None

    @classmethod
    def parse(cls, llm_output):
        action, _ = cls.parse_with_error(llm_output)
        return action

    @classmethod
    def parse_with_error(cls, llm_output):
        _, action, error = cls.parse_response(llm_output)
        return action, error

    @classmethod
    def parse_response(cls, llm_output):
        thought, _, action, error = cls.parse_response_with_notes(llm_output)
        return thought, action, error

    @classmethod
    def parse_response_with_notes(cls, llm_output):
        if not isinstance(llm_output, str) or not llm_output.strip():
            return None, [], None, "model output is empty"
        envelopes = [
            value
            for _, _, value in cls._json_objects(llm_output)
            if isinstance(value, dict)
            and isinstance(value.get("action"), dict)
        ]
        if envelopes:
            if len(envelopes) != 1:
                return (
                    None,
                    [],
                    None,
                    "output contains multiple action envelopes",
                )
            envelope = envelopes[0]
            unknown = set(envelope) - {"thought", "note_updates", "action"}
            if unknown:
                return (
                    None,
                    [],
                    None,
                    f"unknown envelope fields: {sorted(unknown)}",
                )
            thought = envelope.get("thought")
            if not isinstance(thought, str) or not thought.strip():
                return None, [], None, "thought must be a non-empty string"
            try:
                action = cls.validate(envelope["action"])
            except (ActionValidationError, TypeError) as exc:
                return thought.strip(), [], None, str(exc)
            try:
                notes = cls.validate_note_updates(
                    envelope.get("note_updates", [])
                )
            except (ActionValidationError, TypeError) as exc:
                # Preserve a valid action so the runtime can repair or discard
                # only the malformed note updates without changing research path.
                return (
                    thought.strip(),
                    [],
                    action,
                    f"note_updates invalid: {exc}",
                )
            return thought.strip(), notes, action, None

        thought = None
        try:
            action_start, _, action = cls._extract_action(llm_output)

            # Prefer an explicit completed think block when present. Otherwise,
            # treat prose before the final legal JSON action as the thought.
            completed = [
                match
                for match in cls.THINK_PATTERN.finditer(llm_output)
                if match.start() < action_start
            ]
            if completed:
                match = completed[-1]
                thought_text = match.group(1)
                if match.start() < action_start < match.end():
                    thought_text = llm_output[match.start(1) : action_start]
            else:
                thought_text = llm_output[:action_start]
            thought = cls._clean_thought(thought_text)
            return thought, [], action, None
        except (json.JSONDecodeError, ActionValidationError, TypeError) as exc:
            return thought, [], None, str(exc)

    @classmethod
    def validate_note_updates(cls, updates):
        if not isinstance(updates, list):
            raise ActionValidationError("note_updates must be a list")
        if len(updates) > config.NOTE_MAX_COUNT:
            raise ActionValidationError(
                f"note_updates cannot exceed {config.NOTE_MAX_COUNT} operations"
            )
        normalized = []
        for update in updates:
            if not isinstance(update, dict):
                raise ActionValidationError(
                    "each note update must be an object"
                )
            op = update.get("op")
            note_id = update.get("id")
            if op not in {"add", "update", "delete"}:
                raise ActionValidationError(f"unknown note operation: {op!r}")
            if not isinstance(note_id, str) or not note_id.strip():
                raise ActionValidationError("note update id must be non-empty")
            allowed = (
                {"op", "id"}
                if op == "delete"
                else {"op", "id", "text", "evidence_ids", "status"}
            )
            unknown = set(update) - allowed
            if unknown:
                raise ActionValidationError(
                    f"unknown fields for note {op}: {sorted(unknown)}"
                )
            item = {"op": op, "id": note_id.strip()}
            if op != "delete":
                text = update.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ActionValidationError(
                        f"note {op} requires non-empty text"
                    )
                if len(text) > config.NOTE_MAX_CHARACTERS:
                    raise ActionValidationError(
                        "note text cannot exceed "
                        f"{config.NOTE_MAX_CHARACTERS} characters"
                    )
                evidence_ids = update.get("evidence_ids", [])
                if not isinstance(evidence_ids, list) or not all(
                    isinstance(value, str) and value.strip()
                    for value in evidence_ids
                ):
                    raise ActionValidationError(
                        "note evidence_ids must be strings"
                    )
                status = update.get("status", "tentative")
                if status not in {"tentative", "supported", "contradicted"}:
                    raise ActionValidationError(
                        f"invalid note status: {status!r}"
                    )
                item.update(
                    text=text.strip(),
                    evidence_ids=[value.strip() for value in evidence_ids],
                    status=status,
                )
            normalized.append(item)
        return normalized

    @classmethod
    def validate(cls, data):
        if not isinstance(data, dict):
            raise ActionValidationError("action must be a JSON object")
        action_type = data.get("type")
        if action_type not in cls.VALID_TYPES:
            raise ActionValidationError(
                f"unknown action type: {action_type!r}"
            )
        unknown = set(data) - cls.ALLOWED_FIELDS[action_type]
        if unknown:
            raise ActionValidationError(
                f"unknown fields for {action_type}: {sorted(unknown)}"
            )
        if action_type in ("SEARCH", "IMAGE_SEARCH"):
            query = data.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ActionValidationError(
                    f"{action_type}.query must be a non-empty string"
                )
            return {"type": action_type, "query": query.strip()}

        if action_type == "VISUAL_SEARCH":
            image = data.get("image")
            if not isinstance(image, str) or not image.strip():
                raise ActionValidationError(
                    "VISUAL_SEARCH.image must be a non-empty crop_id"
                )
            return {"type": "VISUAL_SEARCH", "image": image.strip()}

        if action_type == "OPEN":
            target = data.get("target")
            if isinstance(target, str) and target.strip():
                return {"type": "OPEN", "target": target.strip()}
            result_id = data.get("result_id")
            if isinstance(result_id, bool) or not isinstance(result_id, int):
                raise ActionValidationError(
                    "OPEN.result_id must be an integer"
                )
            if result_id < 0:
                raise ActionValidationError(
                    "OPEN.result_id must be non-negative"
                )
            return {"type": "OPEN", "result_id": result_id}

        if action_type == "READ":
            evidence_id = data.get("evidence_id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ActionValidationError(
                    "READ.evidence_id must be non-empty"
                )
            return {"type": "READ", "evidence_id": evidence_id.strip()}

        if action_type == "CROP":
            target = data.get("target")
            if not isinstance(target, str) or not target.strip():
                raise ActionValidationError(
                    "CROP.target must be a non-empty string"
                )
            region = cls._validate_region(data.get("region"))
            return {"type": "CROP", "target": target.strip(), "region": region}

        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ActionValidationError(
                "FINISH.answer must be a non-empty string"
            )
        action = {"type": "FINISH", "answer": answer.strip()}
        if "source_urls" in data:
            urls = data["source_urls"]
            if not isinstance(urls, list) or not all(
                isinstance(url, str) for url in urls
            ):
                raise ActionValidationError(
                    "FINISH.source_urls must be a string list"
                )
            action["source_urls"] = urls
        return action

    @staticmethod
    def _validate_region(region):
        if not isinstance(region, dict) or set(region) != {
            "x1",
            "y1",
            "x2",
            "y2",
        }:
            raise ActionValidationError(
                "CROP.region must contain exactly x1, y1, x2, y2"
            )
        try:
            normalized = {key: float(region[key]) for key in region}
        except (TypeError, ValueError):
            raise ActionValidationError(
                "CROP coordinates must be numeric"
            ) from None
        if not all(0.0 <= value <= 1.0 for value in normalized.values()):
            raise ActionValidationError("CROP coordinates must be in [0, 1]")
        width = normalized["x2"] - normalized["x1"]
        height = normalized["y2"] - normalized["y1"]
        if width <= 0 or height <= 0:
            raise ActionValidationError("CROP requires x1 < x2 and y1 < y2")
        if width < config.MIN_CROP_WIDTH or height < config.MIN_CROP_HEIGHT:
            raise ActionValidationError(
                "CROP region is below minimum width or height"
            )
        if width * height < config.MIN_CROP_AREA:
            raise ActionValidationError("CROP region is below minimum area")
        return normalized


class ActionParser(BaseActionParser):
    VALID_TYPES = BaseActionParser.VALID_TYPES | {"NEXT_PAGE"}
    ALLOWED_FIELDS = {
        **BaseActionParser.ALLOWED_FIELDS,
        "OPEN": {"type", "target", "result_id", "modality", "mode", "query"},
        "READ": {"type", "evidence_id"},
        "NEXT_PAGE": {"type"},
    }

    @classmethod
    def _read_parameters(cls, data, action_type):
        modality = data.get("modality")
        if modality not in {"text", "visual", "all"}:
            raise ActionValidationError(
                f"{action_type}.modality must be text, visual, or all"
            )
        mode = data.get("mode")
        if mode not in {"full", "focused"}:
            raise ActionValidationError(
                f"{action_type}.mode must be full or focused"
            )
        query = data.get("query")
        if mode == "focused":
            if not isinstance(query, str) or not query.strip():
                raise ActionValidationError(
                    f"{action_type}.query is required in focused mode"
                )
            query = query.strip()
        elif "query" in data:
            raise ActionValidationError(
                f"{action_type}.query is unavailable in full mode"
            )
        result = {"modality": modality, "mode": mode}
        if query is not None:
            result["query"] = query
        return result

    @classmethod
    def validate(cls, data):
        if not isinstance(data, dict):
            raise ActionValidationError("action must be a JSON object")
        action_type = data.get("type")
        if action_type not in cls.VALID_TYPES:
            raise ActionValidationError(
                f"unknown action type: {action_type!r}"
            )
        unknown = set(data) - cls.ALLOWED_FIELDS[action_type]
        if unknown:
            raise ActionValidationError(
                f"unknown fields for {action_type}: {sorted(unknown)}"
            )
        if action_type == "NEXT_PAGE":
            return {"type": "NEXT_PAGE"}
        if action_type == "OPEN":
            action = {"type": "OPEN"}
            target = data.get("target")
            if isinstance(target, str) and target.strip():
                action["target"] = target.strip()
            else:
                result_id = data.get("result_id")
                if isinstance(result_id, bool) or not isinstance(
                    result_id, int
                ):
                    raise ActionValidationError(
                        "OPEN requires a target or integer result_id"
                    )
                if result_id < 0:
                    raise ActionValidationError(
                        "OPEN.result_id must be non-negative"
                    )
                action["result_id"] = result_id
            action.update(cls._read_parameters(data, "OPEN"))
            return action
        if action_type == "READ":
            evidence_id = data.get("evidence_id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ActionValidationError(
                    "READ.evidence_id must be non-empty"
                )
            return {"type": "READ", "evidence_id": evidence_id.strip()}
        return super().validate(data)


__all__ = ["ActionParser", "ActionValidationError"]
