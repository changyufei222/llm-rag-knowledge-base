from __future__ import annotations

import sys
import unittest
from importlib import import_module
import io
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.answer.generator import REFUSAL_ANSWER, build_answer
from ragkb.config import Settings
from ragkb.runtime_cache import clear_all_runtime_caches


class GeneratorConstraintTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_all_runtime_caches()

    def test_shared_protein_display_name_resolver_prefers_display_fields(self) -> None:
        display = import_module("ragkb.reasoning.display")

        self.assertEqual(
            display.resolve_protein_display_name(
                {
                    "protein_id": "PROT-00007",
                    "protein_display_name": "ITI-D2",
                    "canonical_name": "Should not win",
                }
            ),
            "ITI-D2",
        )

    def test_interaction_affinity_template_answer_uses_evidence_bundle(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"
        contexts = [{"score": 0.93, "content": "Interaction Centered Card: INT-00001", "metadata": {"card_type": "interaction_card_v2"}}]
        evidence_bundle = {
            "query_center": "interaction",
            "anchor": {"interaction_id": "INT-00001", "protein_id": "ITI-D2"},
            "tables": {
                "affinity_data": [
                    {
                        "source": "affinity_data.csv",
                        "chunk_id": "affinity_data:AFF-001",
                        "fields": {"value": "6.2", "unit": "nM", "determination_method": "Experimental"},
                    }
                ]
            },
        }

        answer = build_answer(
            "这个 interaction 的 affinity 是多少",
            contexts,
            settings,
            evidence_bundle=evidence_bundle,
        )

        self.assertIn("INT-00001", answer)
        self.assertIn("ITI-D2", answer)
        self.assertIn("6.2 nM", answer)
        self.assertIn("Experimental", answer)

    def test_interaction_affinity_prefers_human_readable_protein_name(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "What is the affinity of INT-00001 for ITI-D2?",
            [{"score": 0.93, "content": "Interaction Centered Card: INT-00001", "metadata": {"card_type": "interaction_card_v2"}}],
            settings,
            evidence_bundle={
                "query_center": "interaction",
                "anchor": {
                    "interaction_id": "INT-00001",
                    "protein_id": "PROT-00007",
                    "canonical_name": "ITI-D2",
                },
                "tables": {
                    "affinity_data": [
                        {
                            "source": "affinity_data.csv",
                            "chunk_id": "affinity_data:AFF-00001",
                            "fields": {"value": "6.2", "determination_method": "Experimental"},
                        }
                    ]
                },
            },
        )

        self.assertIn("ITI-D2", answer)
        self.assertNotIn("PROT-00007", answer)

    def test_interaction_affinity_template_allows_missing_unit_when_value_exists(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "What is the affinity of INT-00001 for ITI-D2?",
            [{"score": 0.93, "content": "Interaction Centered Card: INT-00001", "metadata": {"card_type": "interaction_card_v2"}}],
            settings,
            evidence_bundle={
                "query_center": "interaction",
                "anchor": {"interaction_id": "INT-00001", "protein_id": "PROT-00007"},
                "tables": {
                    "affinity_data": [
                        {
                            "source": "affinity_data.csv",
                            "chunk_id": "affinity_data:AFF-00001",
                            "fields": {"value": "6.2", "determination_method": "Experimental"},
                        }
                    ]
                },
            },
        )

        self.assertIn("INT-00001", answer)
        self.assertIn("6.2", answer)
        self.assertIn("Experimental", answer)
        self.assertNotIn("None", answer)

    def test_low_score_refusal_blocks_answers(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"
        settings.min_score = 0.15

        answer = build_answer(
            "这个 interaction 的 affinity 是多少",
            [{"score": 0.04, "content": "weak", "metadata": {"card_type": "interaction_card_v2"}}],
            settings,
            evidence_bundle={"query_center": "interaction", "anchor": {"interaction_id": "INT-00001"}, "tables": {}},
        )

        self.assertEqual(answer, REFUSAL_ANSWER)

    def test_broken_evidence_refusal_blocks_affinity_answers(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "这个 interaction 的 affinity 是多少",
            [{"score": 0.91, "content": "strong", "metadata": {"card_type": "interaction_card_v2"}}],
            settings,
            evidence_bundle={"query_center": "interaction", "anchor": {"interaction_id": "INT-00001"}, "tables": {"interactions": []}},
        )

        self.assertEqual(answer, REFUSAL_ANSWER)

    def test_extractive_evidence_table_parses_interaction_card_content_when_metadata_is_sparse(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "table"
        contexts = [
            {
                "score": 0.3546,
                "source": "interaction_cards_v2.jsonl",
                "content": "\n".join(
                    [
                        "Interaction Centered Card: INT-01109",
                        "Identity",
                        "- Interaction ID: INT-01109",
                        "- Domain Id: TBP-00230",
                        "Domain Context",
                        "- Domain Name: R1109_knottin_SEQ_9779986ACEEC",
                        "- Scaffold Type: knottin",
                        "- Sequence: DCAKEGEVCSWGKKC",
                    ]
                ),
                "metadata": {"record_type": "jsonl"},
            }
        ]

        answer = build_answer(
            "请总结 knottin scaffold 证据",
            contexts,
            settings,
        )

        self.assertIn("Evidence (Top-K):", answer)
        self.assertIn("knottin", answer)
        self.assertIn("INT-01109", answer)
        self.assertIn("interaction_cards_v2.jsonl", answer)

    def test_extractive_mode_without_evidence_bundle_uses_top_context_excerpt(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "What does interaction INT-00001 report about protein ITI-D2?",
            [
                {
                    "score": 0.91,
                    "source": "interaction_cards_v2.jsonl",
                    "content": "Interaction Centered Card: INT-00001\nProtein Context\n- Canonical Name: ITI-D2",
                    "metadata": {"record_type": "jsonl"},
                }
            ],
            settings,
            evidence_bundle=None,
        )

        self.assertNotEqual(answer, REFUSAL_ANSWER)
        self.assertIn("Interaction Centered Card: INT-00001", answer)

    def test_interaction_protein_context_template_answer_uses_anchor(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "这个 interaction 对应哪个 protein",
            [{"score": 0.91, "content": "strong", "metadata": {"card_type": "interaction_card_v2"}}],
            settings,
            evidence_bundle={
                "query_center": "interaction",
                "anchor": {"interaction_id": "INT-00001", "protein_id": "ITI-D2"},
                "tables": {"interactions": [{"fields": {"interaction_id": "INT-00001"}}]},
            },
        )

        self.assertIn("INT-00001", answer)
        self.assertIn("ITI-D2", answer)

    def test_protein_structure_template_answer_uses_structure_rows(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "这个 protein 的 structure 怎么样",
            [{"score": 0.91, "content": "strong", "metadata": {"card_type": "protein_card_v2"}}],
            settings,
            evidence_bundle={
                "query_center": "protein",
                "anchor": {"protein_id": "ITI-D2"},
                "tables": {
                    "structural_info": [
                        {
                            "fields": {
                                "structure_id": "STR-001",
                                "method": "Cryo-EM",
                                "flexibility_desc": "moderate",
                            }
                        }
                    ]
                },
            },
        )

        self.assertIn("ITI-D2", answer)
        self.assertIn("Cryo-EM", answer)
        self.assertIn("moderate", answer)

    def test_protein_developability_prefers_human_readable_name(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "How is the developability of protein ITI-D2?",
            [{"score": 0.91, "content": "strong", "metadata": {"card_type": "protein_card_v2"}}],
            settings,
            evidence_bundle={
                "query_center": "protein",
                "anchor": {
                    "protein_id": "PROT-00007",
                    "canonical_name": "ITI-D2",
                },
                "tables": {
                    "cmc_data": [
                        {
                            "fields": {
                                "expression_system": "P. pastoris",
                                "oral_properties": "Medium",
                                "stability_rating": "stable",
                            }
                        }
                    ]
                },
            },
        )

        self.assertIn("ITI-D2", answer)
        self.assertNotIn("PROT-00007", answer)

    def test_protein_developability_uses_protein_display_name_field(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.evidence_mode = "none"

        answer = build_answer(
            "How is the developability of protein ITI-D2?",
            [{"score": 0.91, "content": "strong", "metadata": {"card_type": "protein_card_v2"}}],
            settings,
            evidence_bundle={
                "query_center": "protein",
                "anchor": {
                    "protein_id": "PROT-00007",
                    "protein_display_name": "ITI-D2",
                },
                "tables": {
                    "cmc_data": [
                        {
                            "fields": {
                                "expression_system": "P. pastoris",
                                "oral_properties": "Medium",
                                "stability_rating": "stable",
                            }
                        }
                    ]
                },
            },
        )

        self.assertIn("ITI-D2", answer)
        self.assertNotIn("PROT-00007", answer)

    def test_non_templated_queries_refuse_even_when_openai_mode_requested(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"

        with mock.patch("ragkb.answer.generator._answer_with_openai", side_effect=AssertionError("should not call")):
            answer = build_answer(
                "请写一首关于这个 protein 的诗",
                [{"score": 0.91, "content": "strong", "metadata": {"card_type": "protein_card_v2"}}],
                settings,
                evidence_bundle={
                    "query_center": "protein",
                    "anchor": {"protein_id": "ITI-D2"},
                    "tables": {"cmc_data": [{"fields": {"expression_system": "CHO"}}]},
                },
            )

        self.assertEqual(answer, REFUSAL_ANSWER)

    def test_openai_mode_uses_llm_answer_for_supported_queries(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"

        with mock.patch("ragkb.answer.generator._answer_with_openai", return_value="LLM grounded answer") as llm_answer:
            answer = build_answer(
                "What is the affinity of INT-00001 for ITI-D2?",
                [{"score": 0.93, "content": "Interaction Centered Card: INT-00001", "metadata": {"card_type": "interaction_card_v2"}}],
                settings,
                evidence_bundle={
                    "query_center": "interaction",
                    "anchor": {
                        "interaction_id": "INT-00001",
                        "protein_id": "PROT-00007",
                        "canonical_name": "ITI-D2",
                    },
                    "tables": {
                        "affinity_data": [
                            {
                                "fields": {
                                    "value": "6.2",
                                    "unit": "nM",
                                    "determination_method": "Experimental",
                                }
                            }
                        ]
                    },
                },
            )

        self.assertEqual(answer, "LLM grounded answer")
        llm_answer.assert_called_once()

    def test_openai_mode_forwards_compressed_prompt_to_llm(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"

        with mock.patch("ragkb.answer.generator._answer_with_openai", return_value="Compressed answer") as llm_answer:
            answer = build_answer(
                "What is the affinity of INT-00001 for ITI-D2?",
                [{"score": 0.93, "content": "Interaction Centered Card: INT-00001", "metadata": {"card_type": "interaction_card_v2"}}],
                settings,
                evidence_bundle={
                    "query_center": "interaction",
                    "anchor": {
                        "interaction_id": "INT-00001",
                        "protein_id": "PROT-00007",
                        "canonical_name": "ITI-D2",
                    },
                    "tables": {
                        "affinity_data": [
                            {
                                "fields": {
                                    "value": "6.2",
                                    "unit": "nM",
                                }
                            }
                        ]
                    },
                },
                compression_result={
                    "used": True,
                    "compressed_prompt": "Question: ...\n[1] Set_1\nKeep: 6.2\nKeep: nM",
                    "stats": {"used": True, "pre_tokens": 100, "post_tokens": 30},
                },
            )

        self.assertEqual(answer, "Compressed answer")
        llm_answer.assert_called_once()
        self.assertEqual(
            llm_answer.call_args.kwargs["prompt_override"],
            "Question: ...\n[1] Set_1\nKeep: 6.2\nKeep: nM",
        )

    def test_openai_mode_uses_grounded_csv_draft_when_structured_evidence_is_missing(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"

        contexts = [
            {
                "score": 0.91,
                "content": "File_Name: RAGPPI_Set_1\nProteins_canonical_name: KLK7\nProteins_description: CDSN supports desquamation.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN and supports desquamation.",
                    "Sources_identifier": "Set_1",
                },
            },
            {
                "score": 0.22,
                "content": "Unrelated context",
                "metadata": {"record_type": "jsonl", "interaction_id": "INT-99999"},
            },
        ]

        with mock.patch("ragkb.answer.generator._answer_with_openai", return_value="LLM grounded answer") as llm_answer:
            answer = build_answer(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
                evidence_bundle=None,
            )

        self.assertIn("LLM grounded answer", answer)
        self.assertIn("KLK7", answer)
        self.assertIn("CDSN", answer)
        llm_answer.assert_called_once()
        self.assertEqual(llm_answer.call_args.args[1], [contexts[0]])
        self.assertEqual(
            llm_answer.call_args.kwargs["draft_answer"],
            "KLK7 directly cleaves CDSN and supports desquamation.",
        )

    def test_openai_mode_docx_falls_back_to_exact_field_name_when_llm_picks_wrong_option(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"

        contexts = [
            {
                "score": 0.91,
                "source": "fbtp_methodology_sample.docx",
                "content": (
                    "FBTP Sample Methodology\n"
                    "The FBTP sample workflow was created to unify structured binder cards, methodology notes, and citation evidence into one retrieval layer for question answering and evaluation.\n"
                    "Before a structure is used as evidence, the sample workflow checks three PDB quality metrics: resolution, R-free, and clashscore.\n"
                    "The sample workflow describes backbone flexibility with three signals: B-factor shifts, conformer differences, and local loop displacement around the binding interface.\n"
                    "Each answer returns citation tracing fields in a fixed schema: source title, source identifier, and publication date."
                ),
                "metadata": {"record_type": "docx"},
            }
        ]

        with mock.patch(
            "ragkb.answer.generator._answer_with_openai",
            return_value="The field is source identifier.",
        ):
            answer = build_answer(
                "Which citation field identifies the source itself in the FBTP sample workflow?",
                contexts,
                settings,
                evidence_bundle=None,
            )

        self.assertIn("source title", answer)
        self.assertNotIn("source identifier.", answer)

    def test_openai_mode_docx_falls_back_to_exact_english_term_when_llm_translates_it(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"

        contexts = [
            {
                "score": 0.91,
                "source": "fbtp_methodology_sample.docx",
                "content": (
                    "FBTP Sample Methodology\n"
                    "The FBTP sample workflow was created to unify structured binder cards, methodology notes, and citation evidence into one retrieval layer for question answering and evaluation.\n"
                    "Before a structure is used as evidence, the sample workflow checks three PDB quality metrics: resolution, R-free, and clashscore.\n"
                    "The sample workflow describes backbone flexibility with three signals: B-factor shifts, conformer differences, and local loop displacement around the binding interface.\n"
                    "Each answer returns citation tracing fields in a fixed schema: source title, source identifier, and publication date."
                ),
                "metadata": {"record_type": "docx"},
            }
        ]

        with mock.patch(
            "ragkb.answer.generator._answer_with_openai",
            return_value="The signal is B因子偏移.",
        ):
            answer = build_answer(
                "Which signal in the sample workflow captures thermal-motion-like flexibility changes?",
                contexts,
                settings,
                evidence_bundle=None,
            )

        self.assertIn("B-factor shifts", answer)
        self.assertNotIn("B因子偏移", answer)

    def test_openai_mode_preserves_exact_query_pair_names_when_llm_uses_aliases(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"

        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": (
                    "File_Name: RAGPPI_Set_2\n"
                    "Proteins_canonical_name: MED15\n"
                    "Targets_gene_name: sbp-1\n"
                    "Proteins_description: SREBP activates lipid homeostasis programs."
                ),
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": (
                        "The sterol regulatory element binding protein (SREBP) interacts with the ARC105/MED15 subunit, "
                        "activating target genes involved in lipid homeostasis."
                    ),
                    "Sources_title": "RAGPPI interaction abstract: MED15>sbp-1",
                    "Sources_identifier": "Set_2",
                },
            }
        ]

        with mock.patch(
            "ragkb.answer.generator._answer_with_openai",
            return_value=(
                "The sterol regulatory element binding protein interacts with ARC105/MED15 to activate target genes "
                "involved in lipid homeostasis."
            ),
        ):
            answer = build_answer(
                "What is reported about the interaction between MED15 and sbp-1? Summarize the biological significance concisely.",
                contexts,
                settings,
                evidence_bundle=None,
            )

        self.assertIn("MED15", answer)
        self.assertIn("sbp-1", answer)
        self.assertIn("lipid homeostasis", answer)

    def test_openai_prompt_cache_reuses_identical_llm_prompt(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.evidence_mode = "none"
        settings.prompt_cache_enabled = True

        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=mock.Mock(content="Cached answer"))]
        )
        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": "KLK7 directly cleaves CDSN.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN.",
                    "Sources_identifier": "Set_1",
                },
            }
        ]

        with mock.patch("ragkb.openai_client.get_client", return_value=fake_client):
            first = build_answer(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
                evidence_bundle=None,
            )
            second = build_answer(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
                evidence_bundle=None,
            )

        self.assertEqual(first, second)
        fake_client.chat.completions.create.assert_called_once()

    def test_openai_answer_passes_request_timeout_and_logs_progress(self) -> None:
        generator = import_module("ragkb.answer.generator")
        settings = Settings()
        settings.llm_model = "DeepSeek-V3.2"
        settings.prompt_cache_enabled = False
        settings.openai_request_timeout_seconds = 17.0
        settings.openai_hard_timeout_seconds = 0.0

        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=mock.Mock(content="Timed answer"))]
        )
        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": "KLK7 directly cleaves CDSN.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN.",
                    "Sources_identifier": "Set_1",
                },
            }
        ]

        with (
            mock.patch("ragkb.openai_client.get_client", return_value=fake_client),
            mock.patch.dict("os.environ", {"RAGKB_OPENAI_PROGRESS_LOG": "1"}, clear=False),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            answer = generator._answer_with_openai(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
            )

        self.assertEqual(answer, "Timed answer")
        fake_client.chat.completions.create.assert_called_once()
        self.assertEqual(fake_client.chat.completions.create.call_args.kwargs["timeout"], 17.0)
        self.assertIn("ragkb_openai_request_start", stdout.getvalue())
        self.assertIn("ragkb_openai_request_done", stdout.getvalue())

    def test_openai_answer_disables_thinking_for_controlled_models(self) -> None:
        generator = import_module("ragkb.answer.generator")
        settings = Settings()
        settings.llm_model = "Kimi-K2.5"
        settings.prompt_cache_enabled = False

        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=mock.Mock(content="Timed answer"))]
        )
        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": "KLK7 directly cleaves CDSN.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN.",
                    "Sources_identifier": "Set_1",
                },
            }
        ]

        with mock.patch("ragkb.openai_client.get_client", return_value=fake_client):
            answer = generator._answer_with_openai(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
            )

        self.assertEqual(answer, "Timed answer")
        self.assertEqual(
            fake_client.chat.completions.create.call_args.kwargs["extra_body"],
            {"thinking": {"type": "disabled"}},
        )

    def test_openai_answer_keeps_r1_default_thinking_mode(self) -> None:
        generator = import_module("ragkb.answer.generator")
        settings = Settings()
        settings.llm_model = "DeepSeek-R1"
        settings.prompt_cache_enabled = False

        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=mock.Mock(content="R1 answer"))]
        )
        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": "KLK7 directly cleaves CDSN.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN.",
                    "Sources_identifier": "Set_1",
                },
            }
        ]

        with mock.patch("ragkb.openai_client.get_client", return_value=fake_client):
            answer = generator._answer_with_openai(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
            )

        self.assertEqual(answer, "R1 answer")
        self.assertNotIn("extra_body", fake_client.chat.completions.create.call_args.kwargs)

    def test_openai_answer_disables_thinking_for_qwen_main_model(self) -> None:
        generator = import_module("ragkb.answer.generator")
        settings = Settings()
        settings.llm_model = "Qwen3-235B-A22B-Instruct-2507"
        settings.prompt_cache_enabled = False

        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=mock.Mock(content="Qwen answer"))]
        )
        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": "KLK7 directly cleaves CDSN.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN.",
                    "Sources_identifier": "Set_1",
                },
            }
        ]

        with mock.patch("ragkb.openai_client.get_client", return_value=fake_client):
            answer = generator._answer_with_openai(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
            )

        self.assertEqual(answer, "Qwen answer")
        self.assertEqual(
            fake_client.chat.completions.create.call_args.kwargs["extra_body"],
            {"thinking": {"type": "disabled"}},
        )

    def test_openai_answer_omits_unsupported_baichuan_thinking(self) -> None:
        generator = import_module("ragkb.answer.generator")
        settings = Settings()
        settings.llm_model = "Baichuan-M3"
        settings.prompt_cache_enabled = False

        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=mock.Mock(content="Baichuan answer"))]
        )
        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": "KLK7 directly cleaves CDSN.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN.",
                    "Sources_identifier": "Set_1",
                },
            }
        ]

        with mock.patch("ragkb.openai_client.get_client", return_value=fake_client):
            answer = generator._answer_with_openai(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
            )

        self.assertEqual(answer, "Baichuan answer")
        self.assertNotIn("extra_body", fake_client.chat.completions.create.call_args.kwargs)

    def test_openai_answer_ignores_baichuan_thinking_override(self) -> None:
        generator = import_module("ragkb.answer.generator")
        settings = Settings()
        settings.llm_model = "Baichuan-M3"
        settings.prompt_cache_enabled = False

        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=mock.Mock(content="Baichuan answer"))]
        )
        contexts = [
            {
                "score": 0.91,
                "source": "ragppi_ingest.csv",
                "content": "KLK7 directly cleaves CDSN.",
                "metadata": {
                    "record_type": "csv",
                    "GT_answer": "KLK7 directly cleaves CDSN.",
                    "Sources_identifier": "Set_1",
                },
            }
        ]

        with (
            mock.patch("ragkb.openai_client.get_client", return_value=fake_client),
            mock.patch.dict("os.environ", {"RAGKB_OPENAI_THINKING_MODE": "enabled"}, clear=False),
        ):
            answer = generator._answer_with_openai(
                "What is reported about the interaction between KLK7 and CDSN?",
                contexts,
                settings,
            )

        self.assertEqual(answer, "Baichuan answer")
        self.assertNotIn("extra_body", fake_client.chat.completions.create.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
