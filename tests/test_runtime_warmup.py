from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
from ragkb.runtime_warmup import clear_warmup_cache, warm_runtime


class RuntimeWarmupTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_warmup_cache()

    def test_warm_runtime_calls_real_components_when_enabled(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.answer_mode = "openai"

        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=mock.Mock(
                        return_value=types.SimpleNamespace(
                            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="OK"))]
                        )
                    )
                )
            )
        )

        with (
            mock.patch("ragkb.runtime_warmup.embed_texts", return_value=[[0.1, 0.2, 0.3]]),
            mock.patch(
                "ragkb.runtime_warmup.classify_query_route",
                return_value={"route": "protein-centered", "query_center": "protein", "query_vector": [0.1, 0.2]},
            ),
            mock.patch("ragkb.runtime_warmup.rerank_results", return_value=[{"content": "ranked"}]) as rerank_results,
            mock.patch("ragkb.runtime_warmup.get_client", return_value=fake_client) as get_client,
        ):
            summary = warm_runtime(settings, force=True)

        self.assertTrue(summary["ok"])
        self.assertFalse(summary["cached"])
        self.assertEqual([step["name"] for step in summary["steps"]], ["embeddings", "routing", "reranker", "llm"])
        rerank_results.assert_called_once()
        get_client.assert_called_once()
        fake_client.chat.completions.create.assert_called_once()

    def test_warm_runtime_reuses_cached_summary_without_repeating_real_calls(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.answer_mode = "openai"

        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=mock.Mock(
                        return_value=types.SimpleNamespace(
                            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="OK"))]
                        )
                    )
                )
            )
        )

        with (
            mock.patch("ragkb.runtime_warmup.embed_texts", return_value=[[0.1, 0.2, 0.3]]) as embed_texts,
            mock.patch(
                "ragkb.runtime_warmup.classify_query_route",
                return_value={"route": "protein-centered", "query_center": "protein", "query_vector": [0.1, 0.2]},
            ) as classify_query_route,
            mock.patch("ragkb.runtime_warmup.rerank_results", return_value=[{"content": "ranked"}]) as rerank_results,
            mock.patch("ragkb.runtime_warmup.get_client", return_value=fake_client),
        ):
            first = warm_runtime(settings, force=True)
            second = warm_runtime(settings, force=False)

        self.assertTrue(first["ok"])
        self.assertTrue(second["cached"])
        self.assertEqual(embed_texts.call_count, 1)
        self.assertEqual(classify_query_route.call_count, 1)
        self.assertEqual(rerank_results.call_count, 1)
        fake_client.chat.completions.create.assert_called_once()

    def test_warm_runtime_can_force_real_reranker_warmup_even_when_runtime_rerank_is_disabled(self) -> None:
        settings = Settings()
        settings.reranker_enabled = False
        settings.answer_mode = "openai"

        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=mock.Mock(
                        return_value=types.SimpleNamespace(
                            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="OK"))]
                        )
                    )
                )
            )
        )

        with (
            mock.patch("ragkb.runtime_warmup.embed_texts", return_value=[[0.1, 0.2, 0.3]]),
            mock.patch(
                "ragkb.runtime_warmup.classify_query_route",
                return_value={"route": "protein-centered", "query_center": "protein", "query_vector": [0.1, 0.2]},
            ),
            mock.patch("ragkb.runtime_warmup.rerank_results", return_value=[{"content": "ranked"}]) as rerank_results,
            mock.patch("ragkb.runtime_warmup.get_client", return_value=fake_client),
        ):
            summary = warm_runtime(settings, force=True, include_reranker=True)

        self.assertTrue(summary["ok"])
        self.assertIn("reranker", [step["name"] for step in summary["steps"]])
        rerank_results.assert_called_once()


if __name__ == "__main__":
    unittest.main()
