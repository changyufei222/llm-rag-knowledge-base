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
from ragkb.embeddings import _ensure_transformers_import_compat, embed_texts


class EmbeddingsBgeTests(unittest.TestCase):
    def test_transformers_compat_shim_adds_missing_is_torch_fx_available(self) -> None:
        fake_import_utils = types.SimpleNamespace()
        fake_utils = types.SimpleNamespace(import_utils=fake_import_utils)
        fake_transformers = types.SimpleNamespace(utils=fake_utils)

        with mock.patch.dict(
            sys.modules,
            {
                "transformers": fake_transformers,
                "transformers.utils": fake_utils,
                "transformers.utils.import_utils": fake_import_utils,
            },
        ):
            _ensure_transformers_import_compat()

        self.assertTrue(callable(fake_import_utils.is_torch_fx_available))

    def test_bge_m3_provider_resolves_relative_model_path_against_repo_root(self) -> None:
        settings = Settings()
        settings.embedding_provider = "bge_m3"
        settings.embedding_model = r"..\models\bge-m3-local"
        settings.embedding_dim = 1024

        captured: dict[str, object] = {}

        class FakeBGEM3FlagModel:
            def __init__(self, model_name: str, use_fp16: bool = False) -> None:
                captured["model_name"] = model_name
                captured["use_fp16"] = use_fp16

            def encode(
                self,
                texts: list[str],
                batch_size: int = 8,
                max_length: int = 8192,
                return_dense: bool = True,
                return_sparse: bool = False,
                return_colbert_vecs: bool = False,
            ) -> dict[str, list[list[float]]]:
                return {"dense_vecs": [[0.1] * 1024]}

        fake_module = types.SimpleNamespace(M3Embedder=FakeBGEM3FlagModel)
        expected = str((REPO_ROOT / settings.embedding_model).resolve())

        with mock.patch.dict(
            sys.modules,
            {"FlagEmbedding.inference.embedder.encoder_only.m3": fake_module},
        ):
            embed_texts(["alpha"], settings)

        self.assertEqual(captured["model_name"], expected)

    def test_bge_m3_provider_returns_dense_vectors(self) -> None:
        settings = Settings()
        settings.embedding_provider = "bge_m3"
        settings.embedding_model = "BAAI/bge-m3"
        settings.embedding_dim = 1024

        captured: dict[str, object] = {}

        class FakeBGEM3FlagModel:
            def __init__(self, model_name: str, use_fp16: bool = False) -> None:
                captured["model_name"] = model_name
                captured["use_fp16"] = use_fp16

            def encode(
                self,
                texts: list[str],
                batch_size: int = 8,
                max_length: int = 8192,
                return_dense: bool = True,
                return_sparse: bool = False,
                return_colbert_vecs: bool = False,
            ) -> dict[str, list[list[float]]]:
                captured["texts"] = texts
                captured["batch_size"] = batch_size
                captured["max_length"] = max_length
                captured["return_dense"] = return_dense
                captured["return_sparse"] = return_sparse
                captured["return_colbert_vecs"] = return_colbert_vecs
                return {"dense_vecs": [[0.1] * 1024, [0.2] * 1024]}

        fake_module = types.SimpleNamespace(M3Embedder=FakeBGEM3FlagModel)

        with mock.patch.dict(
            sys.modules,
            {"FlagEmbedding.inference.embedder.encoder_only.m3": fake_module},
        ):
            vectors = embed_texts(["alpha", "beta"], settings)

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 1024)
        self.assertEqual(captured["model_name"], "BAAI/bge-m3")
        self.assertEqual(captured["texts"], ["alpha", "beta"])
        self.assertTrue(captured["return_dense"])
        self.assertFalse(captured["return_sparse"])
        self.assertFalse(captured["return_colbert_vecs"])


if __name__ == "__main__":
    unittest.main()
