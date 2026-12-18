from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"


def _set_hf_endpoint(endpoint: str | None) -> None:
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and convert protein datasets for ragkb")
    parser.add_argument("--dataset", choices=["ragppi", "covunibind"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-rows", type=int, default=50)
    parser.add_argument("--hf-endpoint", default=os.getenv("HF_ENDPOINT", DEFAULT_HF_ENDPOINT))
    parser.add_argument(
        "--covunibind-file",
        default="data/covabdab_binding.parquet",
        help="Dataset file inside InstaDeepAI/CoVUniBind",
    )
    return parser.parse_args()


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def _safe_filename(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prepare_ragppi(output_dir: Path, max_rows: int) -> dict:
    from datasets import load_dataset

    dataset = load_dataset("Youngseung/RAGPPI", split=f"train[:{max_rows}]")

    csv_rows: list[dict] = []
    eval_rows: list[dict] = []
    preview_rows: list[dict] = []

    for row in dataset:
        ppi = _normalize_text(row.get("PPI"))
        protein_a, protein_b = (ppi.split(">", 1) + [""])[:2]
        protein_a = protein_a.strip()
        protein_b = protein_b.strip()
        set_no = _normalize_text(row.get("Set_No"))
        standard = _normalize_text(row.get("Standard"))
        abstract = _normalize_text(row.get("abstract"))
        gt_answer = _normalize_text(row.get("GT_answer"))

        csv_rows.append(
            {
                "File_Name": f"RAGPPI_{set_no}",
                "Scaffold_Category": standard,
                "Proteins_canonical_name": protein_a,
                "Proteins_description": abstract,
                "Targets_gene_name": protein_b,
                "Targets_species_name": "protein interaction",
                "Sources_title": f"RAGPPI interaction abstract: {ppi}",
                "Sources_identifier": set_no,
                "Sources_publication_date": "",
                "PPI": ppi,
                "GT_answer": gt_answer,
                "Dataset_Name": "Youngseung/RAGPPI",
            }
        )

        eval_rows.append(
            {
                "question": f"What is reported about the interaction between {protein_a} and {protein_b}? Summarize the biological significance concisely.",
                "record_type": "csv",
                "ground_truth": gt_answer,
                "expected_answer_contains": [protein_a, protein_b],
                "expected_source_contains": [set_no],
                "tags": ["ragppi", "protein_interaction", standard.lower().replace(" ", "_")],
            }
        )

        preview_rows.append(
            {
                "Set_No": set_no,
                "PPI": ppi,
                "question": eval_rows[-1]["question"],
            }
        )

    csv_path = output_dir / "ragppi_ingest.csv"
    eval_path = output_dir / "ragppi_eval.jsonl"
    preview_path = output_dir / "ragppi_preview.json"

    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8")
    _write_jsonl(eval_path, eval_rows)
    preview_path.write_text(json.dumps(preview_rows[:5], ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "dataset": "ragppi",
        "rows": len(csv_rows),
        "ingest_csv": str(csv_path),
        "eval_jsonl": str(eval_path),
        "preview_json": str(preview_path),
    }


def _prepare_covunibind(output_dir: Path, max_rows: int, covunibind_file: str) -> dict:
    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        repo_id="InstaDeepAI/CoVUniBind",
        repo_type="dataset",
        filename=covunibind_file,
    )
    df = pd.read_parquet(parquet_path).head(max_rows).copy()

    csv_rows: list[dict] = []
    demo_rows: list[dict] = []

    for idx, row in df.iterrows():
        antibody_name = _normalize_text(row.get("antibody_name"))
        antigen_lineage = _normalize_text(row.get("antigen_lineage"))
        pdb_id = _normalize_text(row.get("pdb_id"))
        source_doi = _normalize_text(row.get("source_doi"))
        source_name = _normalize_text(row.get("source_name"))
        epitope_domain = _normalize_text(row.get("epitope_domain"))
        target_type = _normalize_text(row.get("target_type"))
        target_value = _normalize_text(row.get("target_value"))
        structure_resolution = row.get("structure_resolution")
        assay_name = _normalize_text(row.get("assay_name"))
        mutations = _normalize_text(row.get("mutations"))
        epitope_residues = _normalize_text(row.get("epitope_residues"))
        structure_release_date = _normalize_text(row.get("structure_release_date"))

        summary = (
            f"Antibody {antibody_name} targets lineage {antigen_lineage}. "
            f"Target type: {target_type}. Target value: {target_value}. "
            f"Epitope domain: {epitope_domain}. Assay: {assay_name}. "
            f"Mutations: {mutations or 'none reported'}. Epitope residues: {epitope_residues or 'not listed'}."
        )

        csv_rows.append(
            {
                "File_Name": f"CoVUniBind_{pdb_id or idx}",
                "Scaffold_Category": epitope_domain or target_type,
                "Proteins_canonical_name": antibody_name,
                "Proteins_description": summary,
                "Targets_gene_name": antigen_lineage,
                "Targets_species_name": _normalize_text(row.get("antigen_host")),
                "Structural_Info_method": assay_name,
                "PDB_Resolution_A": structure_resolution,
                "Sources_title": source_name,
                "Sources_identifier": source_doi or pdb_id,
                "Sources_publication_date": structure_release_date,
                "target_type": target_type,
                "target_value": target_value,
                "pdb_id": pdb_id,
                "epitope_domain": epitope_domain,
                "epitope_residues": epitope_residues,
                "mutations": mutations,
                "dataset_file": covunibind_file,
                "Dataset_Name": "InstaDeepAI/CoVUniBind",
            }
        )

        demo_rows.append(
            {
                "question": f"Show examples of antibodies targeting {epitope_domain or 'the listed epitope domain'} with structural evidence.",
                "suggested_filter": f"epitope_domain={epitope_domain}" if epitope_domain else "",
                "pdb_id": pdb_id,
                "antibody_name": antibody_name,
            }
        )

    stem = _safe_filename(Path(covunibind_file).stem)
    csv_path = output_dir / f"covunibind_{stem}_ingest.csv"
    demo_path = output_dir / f"covunibind_{stem}_demo_queries.json"
    preview_path = output_dir / f"covunibind_{stem}_preview.json"

    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8")
    demo_path.write_text(json.dumps(demo_rows[:10], ensure_ascii=False, indent=2), encoding="utf-8")
    preview_path.write_text(json.dumps(csv_rows[:3], ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "dataset": "covunibind",
        "rows": len(csv_rows),
        "ingest_csv": str(csv_path),
        "demo_queries_json": str(demo_path),
        "preview_json": str(preview_path),
        "source_file": covunibind_file,
    }


def main() -> None:
    args = _parse_args()
    _set_hf_endpoint(args.hf_endpoint)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "ragppi":
        summary = _prepare_ragppi(output_dir=output_dir, max_rows=args.max_rows)
    else:
        summary = _prepare_covunibind(
            output_dir=output_dir,
            max_rows=args.max_rows,
            covunibind_file=args.covunibind_file,
        )

    summary["hf_endpoint"] = os.getenv("HF_ENDPOINT", "")
    summary_path = output_dir / f"{args.dataset}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
