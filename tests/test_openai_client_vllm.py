from __future__ import annotations

import os
import sys
import unittest
from importlib import import_module
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class OpenAIClientVllmTests(unittest.TestCase):
    def test_vllm_env_aliases_are_used_for_chat_client(self) -> None:
        client_module = import_module("ragkb.openai_client")
        client_module._client = None

        created: dict[str, object] = {}

        class FakeOpenAI:
            def __init__(self, **kwargs: object) -> None:
                created.update(kwargs)

        with mock.patch.object(client_module, "OpenAI", FakeOpenAI), mock.patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "vllm",
                "VLLM_BASE_URL": "http://127.0.0.1:8000/v1",
                "VLLM_API_KEY": "local-key",
                "VLLM_TIMEOUT_SECONDS": "7",
                "VLLM_MAX_RETRIES": "2",
            },
            clear=True,
        ):
            client_module.get_chat_client()
            metadata = client_module.chat_endpoint_metadata()

        self.assertEqual(created["api_key"], "local-key")
        self.assertEqual(created["base_url"], "http://127.0.0.1:8000/v1")
        self.assertEqual(created["timeout"], 7.0)
        self.assertEqual(created["max_retries"], 2)
        self.assertEqual(metadata["provider"], "vllm")


if __name__ == "__main__":
    unittest.main()
