from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from ragkb.ingest.schema_tables_processor import build_and_export_schema_tables


class SchemaProcessorTests(unittest.TestCase):
    def test_schema_processor_exports_raw_and_card_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            schema_dir = Path(temp_dir) / "schema_tables"
            output_dir = Path(temp_dir) / "rag_ready"
            schema_dir.mkdir()

            pd.DataFrame(
                [
                    {
                        "protein_id": "PROT-1",
                        "canonical_name": "ITI-D2",
                        "organism": "Homo sapiens",
                        "description": "Engineered kunitz domain",
                    }
                ]
            ).to_csv(schema_dir / "proteins.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "identifier_id": "ID-1",
                        "protein_id": "PROT-1",
                        "id_type": "UniProt",
                        "id_value": "P00001",
                        "status": "Reviewed",
                    }
                ]
            ).to_csv(schema_dir / "protein_identifiers.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "domain_id": "TBP-1",
                        "protein_id": "PROT-1",
                        "domain_name": "Example Domain",
                        "scaffold_type": "kunitz",
                        "is_engineered": "True",
                    }
                ]
            ).to_csv(schema_dir / "domains.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "interaction_id": "INT-1",
                        "domain_id": "TBP-1",
                        "target_variant_id": "TVAR-1",
                        "interaction_class": "",
                        "is_inhibitory": "True",
                    }
                ]
            ).to_csv(schema_dir / "interactions.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "structure_id": "STR-1",
                        "domain_id": "TBP-1",
                        "method": "",
                        "flexibility_desc": "A:5-10",
                    }
                ]
            ).to_csv(schema_dir / "structural_info.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "cmc_id": "CMC-1",
                        "domain_id": "TBP-1",
                        "expression_system": "",
                        "oral_properties": "Medium",
                        "stability_rating": "Stable",
                    }
                ]
            ).to_csv(schema_dir / "cmc_data.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "affinity_id": "AFF-1",
                        "interaction_id": "INT-1",
                        "determination_method": "Experimental",
                        "value": "6.2",
                        "unit": "nM",
                    }
                ]
            ).to_csv(schema_dir / "affinity_data.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "target_variant_id": "TVAR-1",
                        "target_concept_id": "TGT-1",
                        "species_name": "Homo sapiens",
                        "gene_name_species": "ELANE (human)",
                    }
                ]
            ).to_csv(schema_dir / "target_species_variants.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "target_concept_id": "TGT-1",
                        "gene_name": "ELANE",
                        "protein_name": "Neutrophil elastase",
                        "description": "Serine protease target",
                    }
                ]
            ).to_csv(schema_dir / "targets_conceptual.csv", index=False)

            summary = build_and_export_schema_tables(schema_dir, output_dir)

            raw_rows = [json.loads(line) for line in (output_dir / "raw_records.jsonl").read_text(encoding="utf-8").splitlines()]
            protein_cards = [json.loads(line) for line in (output_dir / "protein_cards.jsonl").read_text(encoding="utf-8").splitlines()]
            interaction_cards = [json.loads(line) for line in (output_dir / "interaction_cards.jsonl").read_text(encoding="utf-8").splitlines()]
            fk_report = json.loads((output_dir / "fk_report.json").read_text(encoding="utf-8"))

        self.assertGreaterEqual(summary["raw_record_count"], 7)
        self.assertEqual(summary["protein_card_count"], 1)
        self.assertEqual(summary["interaction_card_count"], 1)
        self.assertTrue(any(row["metadata"]["table_name"] == "proteins" for row in raw_rows))
        self.assertIn("UniProt", protein_cards[0]["content"])
        self.assertIn("INT-1", protein_cards[0]["content"])
        self.assertIn("6.2", interaction_cards[0]["content"])
        self.assertIn("Neutrophil elastase", interaction_cards[0]["content"])
        self.assertNotIn("nan", protein_cards[0]["content"].lower())
        self.assertNotIn("nan", interaction_cards[0]["content"].lower())
        self.assertIn("interactions.domain_id -> domains.domain_id", fk_report["relationships"])

    def test_schema_processor_exports_dual_center_v2_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            schema_dir = Path(temp_dir) / "schema_tables"
            output_dir = Path(temp_dir) / "rag_ready"
            schema_dir.mkdir()

            pd.DataFrame(
                [
                    {
                        "protein_id": "PROT-1",
                        "canonical_name": "ITI-D2",
                        "organism": "Homo sapiens",
                        "description": "Engineered kunitz domain",
                    }
                ]
            ).to_csv(schema_dir / "proteins.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "domain_id": "TBP-1",
                        "protein_id": "PROT-1",
                        "domain_name": "Example Domain",
                        "scaffold_type": "kunitz",
                        "is_engineered": "True",
                    }
                ]
            ).to_csv(schema_dir / "domains.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "interaction_id": "INT-1",
                        "domain_id": "TBP-1",
                        "target_variant_id": "TVAR-1",
                        "interaction_class": "binding",
                        "is_inhibitory": "True",
                    }
                ]
            ).to_csv(schema_dir / "interactions.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "affinity_id": "AFF-1",
                        "interaction_id": "INT-1",
                        "determination_method": "Experimental",
                        "value": "6.2",
                        "unit": "nM",
                    }
                ]
            ).to_csv(schema_dir / "affinity_data.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "cmc_id": "CMC-1",
                        "domain_id": "TBP-1",
                        "expression_system": "P. pastoris",
                        "oral_properties": "Medium",
                        "stability_rating": "Stable",
                    }
                ]
            ).to_csv(schema_dir / "cmc_data.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "target_variant_id": "TVAR-1",
                        "target_concept_id": "TGT-1",
                        "species_name": "Homo sapiens",
                        "gene_name_species": "ELANE (human)",
                    }
                ]
            ).to_csv(schema_dir / "target_species_variants.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "target_concept_id": "TGT-1",
                        "gene_name": "ELANE",
                        "protein_name": "Neutrophil elastase",
                        "description": "Serine protease target",
                    }
                ]
            ).to_csv(schema_dir / "targets_conceptual.csv", index=False)

            build_and_export_schema_tables(schema_dir, output_dir)

            protein_cards_v2_path = output_dir / "protein_cards_v2.jsonl"
            interaction_cards_v2_path = output_dir / "interaction_cards_v2.jsonl"

            self.assertTrue(protein_cards_v2_path.exists())
            self.assertTrue(interaction_cards_v2_path.exists())

            protein_cards_v2 = [json.loads(line) for line in protein_cards_v2_path.read_text(encoding="utf-8").splitlines()]
            interaction_cards_v2 = [json.loads(line) for line in interaction_cards_v2_path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(protein_cards_v2[0]["metadata"]["query_center"], "protein")
        self.assertEqual(interaction_cards_v2[0]["metadata"]["query_center"], "interaction")
        self.assertTrue(protein_cards_v2[0]["metadata"]["has_affinity"])
        self.assertTrue(protein_cards_v2[0]["metadata"]["has_cmc"])
        self.assertEqual(interaction_cards_v2[0]["metadata"]["target_variant_id"], "TVAR-1")
        self.assertEqual(interaction_cards_v2[0]["metadata"]["target_concept_id"], "TGT-1")
        self.assertIn("Developability Summary", protein_cards_v2[0]["content"])
        self.assertIn("Affinity Summary", interaction_cards_v2[0]["content"])


if __name__ == "__main__":
    unittest.main()
