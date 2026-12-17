"""Expose the paper pipeline through the DeepSearch SDK query interface."""

import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime

from openjiuwen_deepsearch.framework.openjiuwen.agent.search_context import (
    SearchFinalResult,
)
from openjiuwen_deepsearch.framework.openjiuwen.agent.workflow import BaseAgent


class MMSeekerAgent(BaseAgent):
    """Run one independent question per call, with optional trusted local images."""

    async def run(
        self,
        message: str,
        conversation_id: str,
        agent_config: dict,
        report_template: str = "",
        interrupt_feedback: str = "",
        *,
        images: list[str] | None = None,
    ) -> AsyncIterator[str]:
        if report_template or interrupt_feedback:
            raise ValueError("MMSeeker only supports single-turn queries")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("MMSeeker requires a non-empty question")
        if images is not None and (
            not isinstance(images, list) or not all(isinstance(path, str) and path.strip() for path in images)
        ):
            raise ValueError("images must be a list of local file paths")

        # Import only for this mode; other agents do not require the extra.
        try:
            from openjiuwen_deepsearch.algorithm.mmseeker import build_system
        except ModuleNotFoundError as exc:
            raise ImportError("Install openjiuwen-deepsearch[mmseeker] to run this mode") from exc

        system = build_system()
        started = time.monotonic()
        answer = await system.arun(message, user_img=images or None)
        yield SearchFinalResult(
            question=message,
            prediction=answer,
            termination=system.last_trajectory["termination_reason"],
            completion_time=time.monotonic() - started,
            current_date_time=datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")[:-3],
        ).model_dump_json()
