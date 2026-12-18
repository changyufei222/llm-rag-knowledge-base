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

sys.modules.setdefault("psycopg", types.SimpleNamespace(Connection=object))
sys.modules.setdefault("pgvector", types.SimpleNamespace())
sys.modules.setdefault(
    "pgvector.psycopg",
    types.SimpleNamespace(
        Vector=lambda value: value,
        register_vector=lambda conn: None,
    ),
)
sys.modules.setdefault("psycopg.types", types.SimpleNamespace())
sys.modules.setdefault("psycopg.types.json", types.SimpleNamespace(Json=lambda value: value))

from ragkb.config import Settings
from ragkb.retrieval.filters import Filter
from ragkb.retrieval.retriever import _lexical_terms, classify_query_route, retrieve


class RetrieverHybridTests(unittest.TestCase):
    def test_text_design_queries_generate_useful_lexical_terms(self) -> None:
        terms = _lexical_terms(
            "What does citation_field_correctness prevent in citation-oriented answers?",
            record_type="text",
            route="doc",
        )

        lowered_terms = {term.lower() for term in terms}
        self.assertIn("citation_field_correctness", lowered_terms)
        self.assertIn("source title", lowered_terms)

    def test_formal_classifier_uses_embedding_similarity_instead_of_keyword_rules(self) -> None:
        settings = Settings()

        def fake_embed_texts(texts, _settings):
            self.assertGreaterEqual(len(texts), 4)
            return [
                [1.0, 0.0],
                [0.95, 0.05],
                [0.10, 0.90],
                [0.30, 0.70],
            ]

        with mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=fake_embed_texts):
            route = classify_query_route("请给我这个实体的总体质量概况", settings=settings)

        self.assertEqual(route["route"], "protein-centered")
        self.assertEqual(route["query_center"], "protein")

    def test_hybrid_merge_deduplicates_and_promotes_keyword_overlap(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "KLK7 CDSN interaction"

        semantic = [
            {
                "source": "sample.csv",
                "chunk_id": "row_1",
                "content": "generic context",
                "metadata": {"record_type": "csv"},
                "score": 0.2,
            }
        ]
        lexical = [
            {
                "source": "sample.csv",
                "chunk_id": "row_1",
                "content": "generic context",
                "metadata": {"record_type": "csv"},
                "score": 1.0,
            },
            {
                "source": "sample.csv",
                "chunk_id": "row_2",
                "content": "KLK7 directly cleaves CDSN during desquamation",
                "metadata": {"record_type": "csv", "Sources_identifier": "Set_1"},
                "score": 1.0,
            },
        ]

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=[[[0.1, 0.2], [0.9, 0.1], [0.1, 0.9], [0.2, 0.8]], [[0.1, 0.2]]]),
            mock.patch("ragkb.retrieval.retriever.search", return_value=semantic),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=lexical),
        ):
            results = retrieve(query, top_k=3, settings=settings)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["chunk_id"], "row_2")
        self.assertEqual(results[1]["chunk_id"], "row_1")

    def test_reranker_reorders_results_when_enabled(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        query = "R-free clashscore structure quality"

        semantic = [
            {
                "source": "doc.docx",
                "chunk_id": "docx_1",
                "content": "Backbone flexibility uses B-factor shifts.",
                "metadata": {"record_type": "docx"},
                "score": 0.8,
            },
            {
                "source": "doc.docx",
                "chunk_id": "docx_2",
                "content": "Structure quality checks resolution, R-free, and clashscore.",
                "metadata": {"record_type": "docx"},
                "score": 0.3,
            },
        ]

        class FakeFlagReranker:
            def __init__(self, model_name_or_path: str, use_fp16: bool = False) -> None:
                self.model_name_or_path = model_name_or_path
                self.use_fp16 = use_fp16

            def compute_score(self, pairs, **kwargs):
                return [0.1, 0.9]

        fake_module = types.SimpleNamespace(FlagReranker=FakeFlagReranker)

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=[[[0.1, 0.2], [0.2, 0.3], [0.3, 0.2], [0.1, 0.4]], [[0.1, 0.2]]]),
            mock.patch("ragkb.retrieval.retriever.search", return_value=semantic),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
            mock.patch.dict(sys.modules, {"FlagEmbedding": fake_module}),
        ):
            results = retrieve(query, top_k=2, settings=settings)

        self.assertEqual(results[0]["chunk_id"], "docx_2")

    def test_doc_record_types_still_issue_search_requests(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False

        captured: dict[str, object] = {}

        def fake_search(*args, **kwargs):
            captured["record_type"] = kwargs.get("record_type")
            return [
                {
                    "source": "fbtp_methodology_sample.docx",
                    "chunk_id": "docx_1",
                    "content": "The workflow unifies structured binder cards, methodology notes, and citation evidence.",
                    "metadata": {"record_type": "docx"},
                    "score": 0.91,
                }
            ]

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", return_value=[[0.1, 0.2]]),
            mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
        ):
            results = retrieve(
                "Why was the FBTP sample workflow created?",
                top_k=3,
                settings=settings,
                record_type="docx",
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(captured["record_type"], "docx")

    def test_formal_retrieval_routes_protein_queries_to_protein_centered_cards(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "这个 protein 的 developability 怎么样"

        captured: dict[str, object] = {}

        def fake_search(*args, **kwargs):
            captured["record_type"] = kwargs.get("record_type")
            captured["filters"] = kwargs.get("filters") or []
            return [
                {
                    "source": "protein_cards_v2.jsonl",
                    "chunk_id": "protein-v2:ITI-D2",
                    "content": "Protein Centered Card: ITI-D2",
                    "metadata": {"record_type": "jsonl", "card_type": "protein_card_v2", "query_center": "protein"},
                    "score": 0.82,
                }
            ]

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=[[[0.9, 0.1], [0.95, 0.05], [0.05, 0.95], [0.2, 0.8]], [[0.1, 0.2]]]),
            mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
        ):
            results = retrieve(query, top_k=2, settings=settings)

        filters = captured["filters"]
        self.assertEqual(results[0]["chunk_id"], "protein-v2:ITI-D2")
        self.assertEqual(captured["record_type"], "jsonl")
        self.assertTrue(any(isinstance(flt, Filter) and flt.field == "query_center" and flt.value == "protein" for flt in filters))
        self.assertTrue(any(isinstance(flt, Filter) and flt.field == "card_type" and flt.value == "protein_card_v2" for flt in filters))

    def test_formal_retrieval_routes_interaction_queries_to_interaction_centered_cards(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "这个 interaction 的 affinity 是多少"

        captured: dict[str, object] = {}

        def fake_search(*args, **kwargs):
            captured["record_type"] = kwargs.get("record_type")
            captured["filters"] = kwargs.get("filters") or []
            return [
                {
                    "source": "interaction_cards_v2.jsonl",
                    "chunk_id": "interaction-v2:INT-00001",
                    "content": "Interaction Centered Card: INT-00001",
                    "metadata": {"record_type": "jsonl", "card_type": "interaction_card_v2", "query_center": "interaction"},
                    "score": 0.85,
                }
            ]

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=[[[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.3, 0.7]], [[0.1, 0.2]]]),
            mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
        ):
            results = retrieve(query, top_k=2, settings=settings)

        filters = captured["filters"]
        self.assertEqual(results[0]["chunk_id"], "interaction-v2:INT-00001")
        self.assertEqual(captured["record_type"], "jsonl")
        self.assertTrue(any(isinstance(flt, Filter) and flt.field == "query_center" and flt.value == "interaction" for flt in filters))
        self.assertTrue(any(isinstance(flt, Filter) and flt.field == "card_type" and flt.value == "interaction_card_v2" for flt in filters))

    def test_short_interaction_id_query_prefers_exact_identifier_match_even_after_rerank(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"
        query = "INT-00001 affinity"

        semantic = [
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00401",
                "content": "Interaction Centered Card: INT-00401",
                "metadata": {"record_type": "jsonl", "card_type": "interaction_card_v2", "query_center": "interaction", "interaction_id": "INT-00401"},
                "score": 0.83,
            },
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00001",
                "content": "Interaction Centered Card: INT-00001",
                "metadata": {"record_type": "jsonl", "card_type": "interaction_card_v2", "query_center": "interaction", "interaction_id": "INT-00001"},
                "score": 0.78,
            },
        ]

        class FakeFlagReranker:
            def __init__(self, model_name_or_path: str, use_fp16: bool = False) -> None:
                self.model_name_or_path = model_name_or_path

            def compute_score(self, pairs, **kwargs):
                return [0.95, 0.10]

        fake_module = types.SimpleNamespace(FlagReranker=FakeFlagReranker)

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=[[[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.3, 0.7]], [[0.1, 0.2]]]),
            mock.patch("ragkb.retrieval.retriever.search", return_value=semantic),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
            mock.patch.dict(sys.modules, {"FlagEmbedding": fake_module}),
        ):
            results = retrieve(query, top_k=2, settings=settings)

        self.assertEqual(results[0]["chunk_id"], "interaction-v2:INT-00001")

    def test_ambiguous_protein_query_still_searches_protein_center_and_prefers_exact_canonical_name(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "What interactions does protein ITI-D2 have?"

        captured_filters: list[list[Filter]] = []

        def fake_search(*args, **kwargs):
            filters = kwargs.get("filters") or []
            captured_filters.append(filters)
            if any(isinstance(flt, Filter) and flt.field == "query_center" and flt.value == "protein" for flt in filters):
                return [
                    {
                        "source": "protein_cards_v2.jsonl",
                        "chunk_id": "protein-v2:PROT-00007",
                        "content": "Protein Centered Card: ITI-D2",
                        "metadata": {
                            "record_type": "jsonl",
                            "card_type": "protein_card_v2",
                            "query_center": "protein",
                            "protein_id": "PROT-00007",
                            "canonical_name": "ITI-D2",
                        },
                        "score": 0.61,
                    }
                ]
            return [
                {
                    "source": "interaction_cards_v2.jsonl",
                    "chunk_id": "interaction-v2:INT-00001",
                    "content": "Interaction Centered Card: INT-00001\nProtein Context\n- Canonical Name: ITI-D2",
                    "metadata": {
                        "record_type": "jsonl",
                        "card_type": "interaction_card_v2",
                        "query_center": "interaction",
                        "interaction_id": "INT-00001",
                        "protein_id": "PROT-00007",
                    },
                    "score": 0.79,
                }
            ]

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=[[[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.3, 0.7]], [[0.1, 0.2]]]),
            mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
        ):
            results = retrieve(query, top_k=2, settings=settings)

        self.assertEqual(results[0]["chunk_id"], "protein-v2:PROT-00007")
        self.assertTrue(
            any(
                any(isinstance(flt, Filter) and flt.field == "query_center" and flt.value == "protein" for flt in filters)
                for filters in captured_filters
            )
        )

    def test_interaction_name_queries_keep_structured_primary_result_for_explicit_csv_eval(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "What is reported about the interaction between KLK7 and CDSN?"

        search_calls: list[tuple[object, list[Filter]]] = []

        def fake_search(*args, **kwargs):
            record_type = kwargs.get("record_type")
            filters = kwargs.get("filters") or []
            search_calls.append((record_type, filters))
            if record_type == "jsonl":
                return [
                    {
                        "source": "interaction_cards_v2.jsonl",
                        "chunk_id": "interaction-v2:INT-01317",
                        "content": "Interaction Centered Card: INT-01317",
                        "metadata": {
                            "record_type": "jsonl",
                            "card_type": "interaction_card_v2",
                            "query_center": "interaction",
                            "interaction_id": "INT-01317",
                        },
                        "score": 0.32,
                    }
                ]
            if record_type == "csv":
                return [
                    {
                        "source": "ragppi_ingest.csv",
                        "chunk_id": "row_0",
                        "content": "Proteins_canonical_name: KLK7\nProteins_description: CDSN supports desquamation",
                        "metadata": {
                            "record_type": "csv",
                            "Sources_identifier": "Set_1",
                            "Sources_title": "KLK7 CDSN interaction",
                        },
                        "score": 0.10,
                    }
                ]
            return []

        def fake_keyword_search(*args, **kwargs):
            if kwargs.get("record_type") == "csv":
                return [
                    {
                        "source": "ragppi_ingest.csv",
                        "chunk_id": "row_0",
                        "content": "Proteins_canonical_name: KLK7\nProteins_description: CDSN supports desquamation",
                        "metadata": {
                            "record_type": "csv",
                            "Sources_identifier": "Set_1",
                            "Sources_title": "KLK7 CDSN interaction",
                        },
                        "score": 1.0,
                    }
                ]
            return []

        with (
            mock.patch(
                "ragkb.retrieval.retriever.embed_texts",
                side_effect=[[[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.3, 0.7]], [[0.1, 0.2]]],
            ),
            mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
            mock.patch("ragkb.retrieval.retriever.keyword_search", side_effect=fake_keyword_search),
        ):
            results = retrieve(query, top_k=2, settings=settings, record_type="csv")

        self.assertEqual(results[0]["source"], "interaction_cards_v2.jsonl")
        self.assertEqual(len(search_calls), 1)
        self.assertEqual(search_calls[0][0], "jsonl")
        self.assertTrue(any(isinstance(flt, Filter) and flt.field == "query_center" and flt.value == "interaction" for flt in search_calls[0][1]))

    def test_short_interaction_partner_names_keep_structured_primary_result_for_explicit_csv_eval(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "What is reported about the interaction between tan and Asx?"

        keyword_calls: list[tuple[list[str], object]] = []

        def fake_search(*args, **kwargs):
            if kwargs.get("record_type") == "jsonl":
                return [
                    {
                        "source": "interaction_cards_v2.jsonl",
                        "chunk_id": "interaction-v2:INT-00592",
                        "content": "Interaction Centered Card: INT-00592",
                        "metadata": {
                            "record_type": "jsonl",
                            "card_type": "interaction_card_v2",
                            "query_center": "interaction",
                            "interaction_id": "INT-00592",
                        },
                        "score": 0.30,
                    }
                ]
            return []

        def fake_keyword_search(query_terms, *args, **kwargs):
            keyword_calls.append((list(query_terms), kwargs.get("record_type")))
            if kwargs.get("record_type") == "csv":
                return [
                    {
                        "source": "ragppi_ingest.csv",
                        "chunk_id": "row_6",
                        "content": "Proteins_canonical_name: tan\nTargets_gene_name: Asx",
                        "metadata": {
                            "record_type": "csv",
                            "PPI": "tan>Asx",
                            "Proteins_canonical_name": "tan",
                            "Targets_gene_name": "Asx",
                            "GT_answer": "tan and Asx form a tissue-specific regulatory partnership connected to sensory organ development.",
                        },
                        "score": 1.0,
                    }
                ]
            return []

        with (
            mock.patch(
                "ragkb.retrieval.retriever.embed_texts",
                side_effect=[[[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.3, 0.7]], [[0.1, 0.2]]],
            ),
            mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
            mock.patch("ragkb.retrieval.retriever.keyword_search", side_effect=fake_keyword_search),
        ):
            results = retrieve(query, top_k=2, settings=settings, record_type="csv")

        self.assertEqual(results[0]["chunk_id"], "interaction-v2:INT-00592")
        self.assertTrue(keyword_calls)
        self.assertTrue(any(record_type == "jsonl" for _, record_type in keyword_calls))

    def test_explicit_csv_eval_queries_do_not_append_generic_fallback_after_structured_route_hit(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "What is reported about the interaction between KLK7 and CDSN?"

        search_calls: list[tuple[object, list[Filter]]] = []

        def fake_search(*args, **kwargs):
            record_type = kwargs.get("record_type")
            filters = kwargs.get("filters") or []
            search_calls.append((record_type, filters))
            return [
                {
                    "source": "interaction_cards_v2.jsonl",
                    "chunk_id": "interaction-v2:INT-01317",
                    "content": "Interaction Centered Card: INT-01317",
                    "metadata": {
                        "record_type": "jsonl",
                        "card_type": "interaction_card_v2",
                        "query_center": "interaction",
                        "interaction_id": "INT-01317",
                    },
                    "score": 0.44,
                }
            ]

        with (
            mock.patch(
                "ragkb.retrieval.retriever.embed_texts",
                side_effect=[[[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.3, 0.7]], [[0.1, 0.2]]],
            ),
            mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
        ):
            retrieve(query, top_k=2, settings=settings, record_type="csv")

        self.assertEqual(len(search_calls), 1)
        self.assertEqual(search_calls[0][0], "jsonl")
        self.assertTrue(any(isinstance(flt, Filter) and flt.field == "query_center" and flt.value == "interaction" for flt in search_calls[0][1]))

    def test_csv_interaction_pair_match_outweighs_higher_scoring_unrelated_candidate(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "What is reported about the interaction between KLK7 and CDSN?"

        with (
            mock.patch(
                "ragkb.retrieval.retriever.embed_texts",
                side_effect=[[[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.3, 0.7]], [[0.1, 0.2]]],
            ),
            mock.patch(
                "ragkb.retrieval.retriever.search",
                side_effect=[
                    [],
                    [
                        {
                            "source": "ragppi_ingest.csv",
                            "chunk_id": "row_17",
                            "content": "Proteins_canonical_name: LDHA\nTargets_gene_name: SQSTM1",
                            "metadata": {
                                "record_type": "csv",
                                "PPI": "LDHA>SQSTM1",
                                "Proteins_canonical_name": "LDHA",
                                "Targets_gene_name": "SQSTM1",
                            },
                            "score": 0.94,
                        },
                        {
                            "source": "ragppi_ingest.csv",
                            "chunk_id": "row_0",
                            "content": "Proteins_canonical_name: KLK7\nTargets_gene_name: CDSN",
                            "metadata": {
                                "record_type": "csv",
                                "PPI": "KLK7>CDSN",
                                "Proteins_canonical_name": "KLK7",
                                "Targets_gene_name": "CDSN",
                            },
                            "score": 0.24,
                        },
                    ],
                ],
            ),
            mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
        ):
            results = retrieve(query, top_k=2, settings=settings, record_type="csv")

        self.assertEqual(results[0]["chunk_id"], "row_0")
        self.assertGreater(results[0]["entity_score"], results[1]["entity_score"])

    def test_docx_queries_expand_terms_for_methodology_signal_retrieval(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "Which signal in the sample workflow captures alternative backbone conformations?"

        keyword_calls: list[list[str]] = []

        def fake_keyword_search(query_terms, *args, **kwargs):
            keyword_calls.append(list(query_terms))
            if kwargs.get("record_type") == "docx":
                return [
                    {
                        "source": "fbtp_methodology_sample.docx",
                        "chunk_id": "docx_0",
                        "content": "Backbone flexibility signals: B-factor shifts, conformer differences, and local loop displacement around the binding interface.",
                        "metadata": {"record_type": "docx"},
                        "score": 1.0,
                    }
                ]
            return []

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", return_value=[[0.1, 0.2]]),
            mock.patch("ragkb.retrieval.retriever.search", return_value=[]),
            mock.patch("ragkb.retrieval.retriever.keyword_search", side_effect=fake_keyword_search),
        ):
            results = retrieve(query, top_k=2, settings=settings, record_type="docx")

        self.assertEqual(results[0]["chunk_id"], "docx_0")
        self.assertTrue(keyword_calls)
        lowered_terms = {term.lower() for term in keyword_calls[0]}
        self.assertIn("conformer differences", lowered_terms)
        self.assertIn("backbone flexibility", lowered_terms)

    def test_text_queries_can_use_keyword_fallback_for_design_documents(self) -> None:
        settings = Settings()
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
        query = "Which tables capture target context in the normalized database design?"

        keyword_calls: list[list[str]] = []

        def fake_keyword_search(query_terms, *args, **kwargs):
            keyword_calls.append(list(query_terms))
            if kwargs.get("record_type") == "text":
                return [
                    {
                        "source": "rag_database_design.md",
                        "chunk_id": "text_1",
                        "content": "The tables that capture target context in the normalized database design are target_species_variants and targets_conceptual.",
                        "metadata": {"record_type": "text"},
                        "score": 1.0,
                    }
                ]
            return []

        with (
            mock.patch("ragkb.retrieval.retriever.embed_texts", return_value=[[0.1, 0.2]]),
            mock.patch("ragkb.retrieval.retriever.search", return_value=[]),
            mock.patch("ragkb.retrieval.retriever.keyword_search", side_effect=fake_keyword_search),
        ):
            results = retrieve(query, top_k=2, settings=settings, record_type="text")

        self.assertEqual(results[0]["source"], "rag_database_design.md")
        self.assertTrue(keyword_calls)
        lowered_terms = {term.lower() for term in keyword_calls[0]}
        self.assertIn("target context", lowered_terms)
        self.assertIn("target_species_variants", lowered_terms)

    def test_baseline_profile_preserves_pre_patch_interaction_route_behavior(self) -> None:
        settings = Settings()
        settings.retrieval_profile = "baseline_v1"

        def fake_embed_texts(texts, _settings):
            self.assertGreaterEqual(len(texts), 4)
            return [
                [1.0, 0.0],
                [0.95, 0.05],
                [0.10, 0.90],
                [0.30, 0.70],
            ]

        with mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=fake_embed_texts):
            route = classify_query_route(
                "Retrieve the interaction-centered evidence card for a binder-target case.",
                settings=settings,
            )

        self.assertEqual(route["route"], "protein-centered")
        self.assertEqual(route["query_center"], "protein")

    def test_interaction_hybrid_v2_enables_guarded_interaction_route(self) -> None:
        settings = Settings()
        settings.retrieval_profile = "interaction_hybrid_v2"

        def fake_embed_texts(texts, _settings):
            self.assertGreaterEqual(len(texts), 4)
            return [
                [1.0, 0.0],
                [0.95, 0.05],
                [0.10, 0.90],
                [0.30, 0.70],
            ]

        with mock.patch("ragkb.retrieval.retriever.embed_texts", side_effect=fake_embed_texts):
            route = classify_query_route(
                "Retrieve the interaction-centered evidence card for a binder-target case.",
                settings=settings,
            )

        self.assertEqual(route["route"], "interaction-centered")
        self.assertEqual(route["query_center"], "interaction")
        self.assertEqual(route["card_type"], "interaction_card_v2")

    def test_interaction_hybrid_v2_expands_candidate_pool_without_changing_baseline(self) -> None:
        query = "Retrieve the interaction-centered evidence card for a binder-target case."

        def run_with_profile(profile: str) -> int:
            settings = Settings()
            settings.retrieval_profile = profile
            settings.retrieval_mode = "hybrid"
            settings.reranker_enabled = False
            settings.reranker_top_n = 8
            captured: dict[str, int] = {}

            def fake_search(*args, **kwargs):
                captured["top_k"] = kwargs["top_k"]
                return []

            with (
                mock.patch("ragkb.retrieval.retriever.embed_texts", return_value=[[0.1, 0.2]]),
                mock.patch(
                    "ragkb.retrieval.retriever.classify_query_route",
                    return_value={
                        "route": "interaction-centered",
                        "query_center": "interaction",
                        "record_type": "jsonl",
                        "card_type": "interaction_card_v2",
                    },
                ),
                mock.patch("ragkb.retrieval.retriever.search", side_effect=fake_search),
                mock.patch("ragkb.retrieval.retriever.keyword_search", return_value=[]),
            ):
                retrieve(query, top_k=5, settings=settings)
            return captured["top_k"]

        self.assertEqual(run_with_profile("baseline_v1"), 8)
        self.assertEqual(run_with_profile("interaction_hybrid_v2"), 20)


if __name__ == "__main__":
    unittest.main()
