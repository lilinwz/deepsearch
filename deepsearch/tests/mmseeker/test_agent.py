"""Offline checks for the SDK and CLI entry points."""

from unittest.mock import AsyncMock, patch

import pytest

from openjiuwen_deepsearch.framework.openjiuwen.agent.agent_factory import AgentFactory
from openjiuwen_deepsearch.framework.openjiuwen.agent.search_context import (
    SearchFinalResult,
)

BUILD = "openjiuwen_deepsearch.algorithm.mmseeker.build_system"


@pytest.mark.asyncio
async def test_mmseeker_factory():
    config = {"search_mode": "mmseeker"}
    agent = AgentFactory().create_agent(config)
    with patch(BUILD) as build:
        system = build.return_value
        system.arun = AsyncMock(return_value="Paris")
        system.last_trajectory = {"termination_reason": "model_finish"}
        chunks = [item async for item in agent.run("Where?", "test", config)]
        system.arun.assert_awaited_once_with("Where?", user_img=None)
        assert len(chunks) == 1
        result = SearchFinalResult.model_validate_json(chunks[0])
        assert result.prediction == "Paris"
        assert result.termination == "model_finish"


def test_cli_passes_images(capsys):
    from main import main

    with patch(BUILD) as build:
        system = build.return_value
        system.arun = AsyncMock(return_value="Paris")
        system.last_trajectory = {"termination_reason": "model_finish"}
        with pytest.raises(SystemExit, match="2"):
            main(["--search_mode", "mmseeker"])
        assert main(["--search_mode", "mmseeker", "--query", "Where?", "--image", "a.jpg", "--image", "b.jpg"]) == 0
        system.arun.assert_awaited_once_with("Where?", user_img=["a.jpg", "b.jpg"])
        assert "Paris" in capsys.readouterr().out
