from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from transformers import PreTrainedTokenizerBase


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
import ragkb.retrieval.reranker as reranker_module
from ragkb.retrieval.reranker import rerank_results
from ragkb.runtime_cache import clear_all_runtime_caches


class FormalRerankerTests(unittest.TestCase):
    def setUp(self) -> None:
        reranker_module._FLAG_RERANKER = None
        reranker_module._FLAG_RERANKER_MODEL = None
        clear_all_runtime_caches()

    def test_flagembedding_reranker_is_used_when_configured(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        settings.reranker_model = "BAAI/bge-reranker-v2-m3"

        captured: dict[str, object] = {}

        class FakeFlagReranker:
            def __init__(self, model_name_or_path: str, use_fp16: bool = False) -> None:
                captured["model_name"] = model_name_or_path
                captured["use_fp16"] = use_fp16

            def compute_score(self, pairs, **kwargs):
                captured["pairs"] = pairs
                return [0.1, 0.9]

        fake_module = types.SimpleNamespace(FlagReranker=FakeFlagReranker)
        results = [
            {"source": "a", "chunk_id": "1", "content": "weak match", "metadata": {}, "score": 0.8},
            {"source": "b", "chunk_id": "2", "content": "strong match", "metadata": {}, "score": 0.3},
        ]

        with mock.patch.dict(sys.modules, {"FlagEmbedding": fake_module}):
            reranked = rerank_results("strong match", results, settings)

        self.assertEqual(reranked[0]["chunk_id"], "2")
        self.assertEqual(captured["model_name"], "BAAI/bge-reranker-v2-m3")
        self.assertEqual(
            captured["pairs"],
            [["strong match", "weak match"], ["strong match", "strong match"]],
        )

    def test_reranker_raises_when_flagembedding_missing(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        results = [
            {"source": "doc", "chunk_id": "1", "content": "KLK7 cleaves CDSN", "metadata": {}, "score": 0.2},
            {"source": "doc", "chunk_id": "2", "content": "generic context", "metadata": {}, "score": 0.8},
        ]

        with mock.patch.dict(sys.modules, {"FlagEmbedding": None}):
            with self.assertRaises(Exception):
                rerank_results("KLK7 CDSN", results, settings)

    def test_flagembedding_reranker_uses_resolved_local_model_path(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        settings.reranker_model = "..\\models\\bge-reranker-v2-m3"

        captured: dict[str, object] = {}

        class FakeFlagReranker:
            def __init__(self, model_name_or_path: str, use_fp16: bool = False) -> None:
                captured["model_name"] = model_name_or_path
                captured["use_fp16"] = use_fp16

            def compute_score(self, pairs, **kwargs):
                return [0.9]

        fake_module = types.SimpleNamespace(FlagReranker=FakeFlagReranker)
        results = [{"source": "a", "chunk_id": "1", "content": "match", "metadata": {}, "score": 0.8}]

        with mock.patch.dict(sys.modules, {"FlagEmbedding": fake_module}):
            rerank_results("match", results, settings)

        self.assertEqual(
            captured["model_name"],
            str((REPO_ROOT / ".." / "models" / "bge-reranker-v2-m3").resolve()),
        )

    def test_flagembedding_reranker_replaces_incompatible_tokenizer_with_fast_tokenizer(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        settings.reranker_model = "BAAI/bge-reranker-v2-m3"

        class SlowTokenizer:
            model_input_names = ["input_ids", "token_type_ids", "attention_mask"]

            def _get_padding_truncation_strategies(self, padding=False, truncation=None, max_length=None, pad_to_multiple_of=None, verbose=True, **kwargs):
                return (False, truncation, max_length, kwargs)

            def num_special_tokens_to_add(self, pair: bool = False):
                return 3 if pair else 2

            def truncate_sequences(self, ids, pair_ids=None, num_tokens_to_remove=0, truncation_strategy=None, stride=0):
                if not pair_ids or num_tokens_to_remove <= 0:
                    return ids, pair_ids, []
                return ids, pair_ids[:-num_tokens_to_remove], pair_ids[-num_tokens_to_remove:]

            def build_inputs_with_special_tokens(self, ids, pair_ids=None):
                if pair_ids is None:
                    return [101] + list(ids) + [102]
                return [101] + list(ids) + [102] + list(pair_ids) + [102]

            def create_token_type_ids_from_sequences(self, ids, pair_ids=None):
                if pair_ids is None:
                    return [0] * (len(ids) + 2)
                return [0] * (len(ids) + 2) + [1] * (len(pair_ids) + 1)

            def get_special_tokens_mask(self, ids, pair_ids=None):
                if pair_ids is None:
                    return [1] + [0] * len(ids) + [1]
                return [1] + [0] * len(ids) + [1] + [0] * len(pair_ids) + [1]

            def _eventual_warn_about_too_long_sequence(self, input_ids, max_length, verbose):
                return None

            def pad(self, encoded_inputs, max_length=None, padding=False, pad_to_multiple_of=None, padding_side=None, return_attention_mask=True):
                if return_attention_mask:
                    encoded_inputs["attention_mask"] = [1] * len(encoded_inputs["input_ids"])
                return encoded_inputs

        fast_tokenizer = mock.Mock()
        fast_tokenizer.prepare_for_model = mock.Mock()

        class FakeFlagReranker:
            def __init__(self, model_name_or_path: str, use_fp16: bool = False) -> None:
                self.tokenizer = SlowTokenizer()

            def compute_score(self, pairs, **kwargs):
                return [0.9]

        fake_module = types.SimpleNamespace(FlagReranker=FakeFlagReranker)

        with (
            mock.patch.dict(sys.modules, {"FlagEmbedding": fake_module}),
            mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=fast_tokenizer) as from_pretrained,
        ):
            reranker = reranker_module._get_flagembedding_reranker(settings)

        self.assertIs(reranker.tokenizer, fast_tokenizer)
        from_pretrained.assert_called_once_with("BAAI/bge-reranker-v2-m3", use_fast=True)

    def test_flagembedding_reranker_binds_prepare_for_model_when_fast_tokenizer_unavailable(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        settings.reranker_model = "BAAI/bge-reranker-v2-m3"

        class XLMRobertaTokenizer:
            model_input_names = ["input_ids", "token_type_ids", "attention_mask"]
            cls_token_id = 101
            sep_token_id = 102
            pad_token_id = 0
            padding_side = "right"

        class FakeFlagReranker:
            def __init__(self, model_name_or_path: str, use_fp16: bool = False) -> None:
                self.tokenizer = XLMRobertaTokenizer()

            def compute_score(self, pairs, **kwargs):
                return [0.9]

        fake_module = types.SimpleNamespace(FlagReranker=FakeFlagReranker)

        with (
            mock.patch.dict(sys.modules, {"FlagEmbedding": fake_module}),
            mock.patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("no fast tokenizer")),
        ):
            reranker = reranker_module._get_flagembedding_reranker(settings)

        self.assertTrue(hasattr(reranker.tokenizer, "prepare_for_model"))
        prepared = reranker.tokenizer.prepare_for_model(
            [11, 12],
            [21, 22, 23],
            truncation="only_second",
            max_length=8,
            padding=False,
        )
        self.assertEqual(prepared["input_ids"], [101, 11, 12, 102, 102, 21, 22, 102])
        self.assertEqual(prepared["token_type_ids"], [0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(prepared["attention_mask"], [1, 1, 1, 1, 1, 1, 1, 1])
        self.assertIsNotNone(getattr(PreTrainedTokenizerBase, "prepare_for_model", None))

    def test_reranker_cache_reuses_previous_scores(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        settings.rerank_cache_enabled = True

        fake_model = mock.Mock()
        fake_model.compute_score.return_value = [0.1, 0.9]
        results = [
            {"source": "a", "chunk_id": "1", "content": "weak match", "metadata": {}, "score": 0.8},
            {"source": "b", "chunk_id": "2", "content": "strong match", "metadata": {}, "score": 0.3},
        ]

        with mock.patch("ragkb.retrieval.reranker._get_flagembedding_reranker", return_value=fake_model):
            first = rerank_results("strong match", results, settings)
            second = rerank_results("strong match", results, settings)

        self.assertEqual(first[0]["chunk_id"], second[0]["chunk_id"])
        fake_model.compute_score.assert_called_once()


if __name__ == "__main__":
    unittest.main()
