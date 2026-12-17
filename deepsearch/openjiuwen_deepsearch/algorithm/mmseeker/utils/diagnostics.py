"""Task-agnostic diagnostics for MMSeeker trajectories."""

from __future__ import annotations

from collections import Counter

POLICY_REJECTION_CODES = {
    "multi_image_coverage_incomplete",
    "retrieval_required_before_finish",
}
DUPLICATE_ACTION_CODES = {
    "duplicate_crop",
    "repeated_failed_action",
    "repeated_successful_action",
}
INFRASTRUCTURE_CODES = {
    "browser_unavailable",
    "http_403",
    "http_429",
    "http_5xx",
    "page_load_timeout",
    "search_timeout",
}


def _error_code(step: dict) -> str | None:
    error = step.get("error")
    if not isinstance(error, dict):
        observation = step.get("tool_observation") or {}
        error = observation.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        return str(code) if code else None
    return None


def trajectory_diagnostics(
    trajectory: dict,
    *,
    correct: bool | None = None,
) -> dict:
    """Return orthogonal metrics plus one coarse primary attribution."""
    codes = Counter(
        code
        for step in trajectory.get("steps", [])
        if (code := _error_code(step))
    )
    parse_invalid = codes["invalid_action"]
    policy_rejection = sum(codes[code] for code in POLICY_REJECTION_CODES)
    duplicate_action = sum(codes[code] for code in DUPLICATE_ACTION_CODES)
    infrastructure = sum(codes[code] for code in INFRASTRUCTURE_CODES)
    tool_failure = 0
    successful_verification = 0
    successful_retrieval = 0
    for step in trajectory.get("steps", []):
        observation = step.get("tool_observation") or {}
        observation_type = observation.get("observation_type")
        if observation_type == "tool_error":
            tool_failure += 1
        if observation.get("ok") and observation_type in {
            "image_search_results",
            "search_results",
        }:
            successful_retrieval += 1
        if observation.get("ok") and observation_type in {
            "crop_created",
            "evidence_focused",
            "evidence_full_page",
            "page_visual",
            "visual_search_results",
        }:
            successful_verification += 1

    termination_reason = trajectory.get("termination_reason") or "unknown"
    forced_finish = termination_reason.endswith("_forced_finish")
    candidate_only_finish = bool(
        termination_reason == "model_finish"
        and successful_retrieval
        and not successful_verification
    )
    action_error_free = not any(
        (
            parse_invalid,
            policy_rejection,
            duplicate_action,
            tool_failure,
        )
    )

    if forced_finish:
        primary = "forced_answer"
    elif infrastructure or tool_failure:
        primary = "infrastructure"
    elif policy_rejection:
        primary = "pipeline_policy"
    elif duplicate_action or candidate_only_finish:
        primary = "model_policy"
    elif correct is False:
        primary = "model_perception_or_reasoning"
    elif correct is True:
        primary = "correct"
    else:
        primary = "unattributed"

    return {
        "primary_attribution": primary,
        "parse_invalid": parse_invalid,
        "policy_rejection": policy_rejection,
        "tool_failure": tool_failure,
        "infrastructure_error": infrastructure,
        "duplicate_action": duplicate_action,
        "forced_finish": forced_finish,
        "candidate_only_finish": candidate_only_finish,
        "action_error_free": action_error_free,
        "successful_retrieval_actions": successful_retrieval,
        "successful_verification_actions": successful_verification,
        "error_codes": dict(sorted(codes.items())),
    }
