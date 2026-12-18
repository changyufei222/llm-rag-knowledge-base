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


class ConfigSettingsTests(unittest.TestCase):
    def test_settings_auto_loads_repo_dotenv_when_process_env_is_empty(self) -> None:
        config = import_module("ragkb.config")
        config._DOTENV_LOADED = False

        with mock.patch.dict(os.environ, {}, clear=True):
            settings = config.Settings()

        self.assertEqual(settings.pg_table, "rag_documents_bge_m3")
        self.assertEqual(settings.embedding_model, "..\\models\\bge-m3-local")
        self.assertEqual(settings.llm_model, "DeepSeek-V3.2")


if __name__ == "__main__":
    unittest.main()
