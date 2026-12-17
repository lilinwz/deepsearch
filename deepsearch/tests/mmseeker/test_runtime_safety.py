"""Offline regression tests for the paper CLI and inference pipeline."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from openjiuwen_deepsearch.algorithm.mmseeker.agent import Agent
from openjiuwen_deepsearch.algorithm.mmseeker.config import config
from openjiuwen_deepsearch.algorithm.mmseeker.pipeline import MMSeeker
from openjiuwen_deepsearch.algorithm.mmseeker.tools.search import SearchEngine
from openjiuwen_deepsearch.algorithm.mmseeker.utils.llm import LLMClient

ROOT = Path(__file__).resolve().parents[2] / "examples" / "mmseeker"


class RuntimeSafetyTests(unittest.TestCase):
    def test_input_aliases_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "seed.jsonl"
            source.write_bytes(b"{}\n")
            link = root / "link"
            link.symlink_to(source)
            alias = root / "alias"
            alias.hardlink_to(source)
            for output in (source, link, alias):
                with self.subTest(output=output):
                    result = subprocess.run(
                        [
                            sys.executable,
                            "data/run.py",
                            "--input",
                            source,
                            "--output",
                            output,
                        ],
                        cwd=ROOT,
                        env=dict(os.environ, CACHE_DIR=str(root / "cache")),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("different files", result.stderr)
                    self.assertEqual(source.read_bytes(), b"{}\n")

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_private_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            subprocess.run(
                [sys.executable, "run.py", "--help"],
                cwd=ROOT,
                env=dict(os.environ, CACHE_DIR=str(cache)),
                capture_output=True,
                check=True,
                umask=0o022,
            )
            for path in (cache, cache / "trajectories", cache / "user_images"):
                self.assertEqual(path.stat().st_mode & 0o777, 0o700)

    def test_export_switch_preserves_model_requests(self):
        client = Mock()
        create = client.chat.completions.create
        choice = Mock()
        choice.message.content = json.dumps(
            {
                "thought": "Done",
                "note_updates": [],
                "action": {
                    "type": "FINISH",
                    "answer": "Paris",
                    "source_urls": [],
                },
            }
        )
        create.return_value.choices = [choice]
        system = MMSeeker(
            Agent(LLMClient(client=client)),
            Mock(),
            Mock(browser_config={}),
            Mock(),
            Mock(),
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(config, "TRAJECTORY_DIR", directory),
            patch.object(config, "SAVE_TRAJECTORY", True),
        ):
            question = "Capital of France?"
            self.assertEqual(system.run(question), "Paris")
            requests = list(create.call_args_list)
            self.assertTrue(requests)
            path = Path(system.last_trajectory_path)
            self.assertTrue(path.is_file())
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            create.reset_mock()
            config.SAVE_TRAJECTORY = False
            self.assertEqual(system.run(question), "Paris")
            self.assertEqual(create.call_args_list, requests)
            self.assertIsNone(system.last_trajectory_path)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_provider_errors_do_not_echo_credentials(self):
        client = Mock()
        client.chat.completions.create.side_effect = ValueError("secret-key")
        llm = LLMClient(client=client, sleep_fn=lambda _: None)
        with self.assertRaises(RuntimeError) as raised:
            llm.generate("system", "query")
        self.assertNotIn("secret-key", str(raised.exception))
        session = Mock()
        response = session.post.return_value
        response.status_code = 403
        response.json.return_value = {"message": "bad key: secret-key"}
        engine = SearchEngine(api_key="secret-key", session=session)
        _, error = engine._post("web", {"q": "test"})
        self.assertEqual(error, "HTTP 403")
