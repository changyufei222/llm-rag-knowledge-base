from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


SCAFFOLD_ALIASES = {
    "kunitz": "small disulfide-rich protease-inhibitor fold",
    "knottin": "compact cystine-knot miniprotein fold",
    "nanobody": "single-domain antibody-like binder fold",
    "affibody": "small three-helix engineered binder scaffold",
    "monobody": "fibronectin type III-like binder scaffold",
    "darpin": "ankyrin-repeat engineered binder scaffold",
}

ORGANISM_ALIASES = {
    "Homo sapiens": "human-source",
    "Dendroaspis angusticeps": "mamba-venom-source",
    "Pireneitega luctuosa": "spider-venom-source",
}

SEMANTIC_REWRITES = {
    "engineered": "lab-designed",
    "human-derived": "human-source",
    "domains": "binding modules",
    "domain": "binding module",
    "inhibit": "block",
    "inhibits": "blocks",
    "inhibitory": "blocking",
    "serine protease inhibitor": "protease blocker",
    "blocks": "suppresses",
    "voltage-gated potassium channels": "Kv ion channels",
    "voltage-gated sodium channel": "Nav ion channel",
    "insecticidal toxin": "arthropod toxin-like binder",
    "toxin": "venom-derived bioactive peptide",
    "binds to": "recognizes",
    "binding": "recognition",
    "neutrophil elastase": "elastase enzyme",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _field(content: str, label: str) -> str:
    pattern = re.compile(rf"^\s*-\s*{re.escape(label)}:\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)
    match = pattern.search(content)
    return match.group(1).strip() if match else ""


def _short_description(text: str, *, max_words: int = 10) -> str:
    cleaned = re.sub(r"\{ECO:[^}]+\}", "", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    words = cleaned.split()
    return " ".join(words[:max_words]).strip(" .,;:")


def _semantic_phrase(text: str, *, max_words: int = 8) -> str:
    cleaned = _short_description(text, max_words=max_words)
    cleaned = re.sub(r"\b[A-Z0-9]{1,6}[-_][A-Z0-9.-]+\b", "", cleaned)
    for source, target in sorted(SEMANTIC_REWRITES.items(), key=lambda item: len(item[0]), reverse=True):
        cleaned = re.sub(re.escape(source), target, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,;:")
    return cleaned


def _semantic_scaffold(scaffold: str) -> str:
    lowered = str(scaffold or "").strip().lower()
    return SCAFFOLD_ALIASES.get(lowered, f"{lowered} fold" if lowered else "known binder fold")


def _semantic_organism(organism: str) -> str:
    value = str(organism or "").strip()
    return ORGANISM_ALIASES.get(value, "the recorded source organism" if value else "the recorded biological source")


def _domain_hint(domain_name: str, *, style: str) -> str:
    if style != "semantic_abstract" and _is_useful(domain_name):
        return f"the domain is named '{domain_name}', "
    return "the exact domain name is withheld, "


def _is_useful(value: str) -> bool:
    lowered = str(value or "").strip().lower()
    return bool(lowered and lowered not in {"n/a", "na", "nan", "unknown", "none", "null"})


def _looks_like_identifier_or_name(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return True
    if re.fullmatch(r"[A-Za-z]{0,4}\d+[A-Za-z0-9(). -]*", value):
        return True
    tokens = re.findall(r"[A-Za-z]+", value)
    if tokens and len(tokens) <= 3 and any(re.search(r"\d", token) for token in tokens):
        return True
    return False


def _looks_like_patent_title(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    letters = re.findall(r"[A-Za-z]", value)
    uppercase = re.findall(r"[A-Z]", value)
    return bool(letters and len(uppercase) / max(len(letters), 1) > 0.75 and len(value.split()) >= 4)


def _is_semantic_abstract_candidate(*, description: str, canonical: str, domain_name: str = "") -> bool:
    desc = str(description or "").strip()
    if len(desc.split()) < 5:
        return False
    if _looks_like_patent_title(desc):
        return False
    if canonical and canonical.lower() in desc.lower():
        return False
    if domain_name and domain_name.lower() in desc.lower():
        return False
    if _looks_like_identifier_or_name(desc):
        return False
    return True


def _protein_rows(cards: list[dict[str, Any]], limit: int, *, style: str, offset: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    skipped = 0
    for card in cards:
        metadata = card.get("metadata", {}) or {}
        content = str(card.get("content", ""))
        canonical = str(metadata.get("canonical_name") or "")
        organism = str(metadata.get("organism") or "")
        description = _short_description(_field(content, "Description"), max_words=12)
        scaffold_match = re.search(r"scaffold=([^|\n]+)", content, flags=re.IGNORECASE)
        scaffold = scaffold_match.group(1).strip() if scaffold_match else ""
        oral = _field(content, "CMC-00001")
        if "oral=" in oral:
            oral = oral.split("oral=", 1)[1].split("|", 1)[0].strip()
        else:
            oral = ""

        if not (_is_useful(canonical) and _is_useful(description)):
            continue
        if style == "semantic_abstract" and not _is_semantic_abstract_candidate(
            description=description,
            canonical=canonical,
        ):
            continue

        source = str(card.get("source", "protein_cards_v2.jsonl"))
        expected_terms = [canonical]
        if _is_useful(scaffold):
            expected_terms.append(scaffold)
        if _is_useful(organism):
            expected_terms.append(organism)

        semantic_desc = _semantic_phrase(description or canonical, max_words=8)
        scaffold_phrase = _semantic_scaffold(scaffold)
        organism_phrase = _semantic_organism(organism)

        if style == "semantic_abstract":
            question = (
                "Find the protein-centered card for a binder described only by abstract properties: "
                f"{semantic_desc or 'a flexible-backbone binder'}, "
                f"using a {scaffold_phrase}, from a {organism_phrase} context"
            )
        else:
            question = (
                "Find the protein card for the binder described as "
                f"'{description}'"
            )
        if style != "semantic_abstract" and _is_useful(scaffold):
            question += f", with a {scaffold} scaffold"
        if style != "semantic_abstract" and _is_useful(organism):
            question += f", from {organism}"
        if _is_useful(oral):
            question += f", and oral developability marked {oral}"
        question += ". Do not rely on database identifiers; summarize the matched protein identity."
        if question in seen_questions:
            continue
        seen_questions.add(question)
        if skipped < offset:
            skipped += 1
            continue

        rows.append(
            {
                "question": question,
                "record_type": "csv",
                "expected_answer_contains": expected_terms[:3],
                "expected_source_contains": [source],
                "expected_chunk_contains": [str(card.get("chunk_id", ""))],
                "ground_truth": f"The intended protein card is {canonical}.",
                "tags": [
                    "fbbp_semantic_hard",
                    "protein_card_v2",
                    "paraphrase",
                    "no_explicit_id",
                    style,
                ],
            }
        )
        if len(rows) >= limit:
            break
    return rows


def _interaction_rows(cards: list[dict[str, Any]], limit: int, *, style: str, offset: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    skipped = 0
    for card in cards:
        metadata = card.get("metadata", {}) or {}
        content = str(card.get("content", ""))
        canonical = _field(content, "Canonical Name")
        organism = _field(content, "Organism")
        description = _short_description(_field(content, "Description"), max_words=12)
        domain_name = _field(content, "Domain Name")
        scaffold = _field(content, "Scaffold Type")
        engineered = _field(content, "Is Engineered")
        inhibitory = _field(content, "Is Inhibitory")
        interaction_id = str(metadata.get("interaction_id") or "")

        if not (_is_useful(canonical) and _is_useful(domain_name) and _is_useful(scaffold)):
            continue
        if style == "semantic_abstract" and not _is_semantic_abstract_candidate(
            description=description,
            canonical=canonical,
            domain_name=domain_name,
        ):
            continue

        source = str(card.get("source", "interaction_cards_v2.jsonl"))
        expected_terms = [interaction_id, canonical, scaffold]
        expected_terms = [term for term in expected_terms if _is_useful(term)]

        semantic_desc = _semantic_phrase(description or canonical, max_words=8)
        scaffold_phrase = _semantic_scaffold(scaffold)
        organism_phrase = _semantic_organism(organism)

        if style == "semantic_abstract":
            question = (
                "Retrieve the interaction-centered evidence card for a binder-target case where "
                f"the protein role is paraphrased as {semantic_desc or 'a functional binder'}, "
                f"{_domain_hint(domain_name, style=style)}"
                f"and the fold should be recognized as a {scaffold_phrase}"
            )
        else:
            question = (
                "Retrieve the interaction evidence card for the case where "
                f"the protein is described as '{description or canonical}', "
                f"the domain is named '{domain_name}', and the scaffold class is {scaffold}"
            )
        if style != "semantic_abstract" and _is_useful(organism):
            question += f" in {organism}"
        elif style == "semantic_abstract":
            question += f" from a {organism_phrase} context"
        if _is_useful(engineered):
            label = "lab-designed flag" if style == "semantic_abstract" else "engineered status"
            question += f"; {label} is {engineered}"
        if _is_useful(inhibitory):
            label = "blocking-activity flag" if style == "semantic_abstract" else "inhibitory status"
            question += f"; {label} is {inhibitory}"
        question += ". Avoid using the interaction identifier in the query; summarize the matched evidence."
        if question in seen_questions:
            continue
        seen_questions.add(question)
        if skipped < offset:
            skipped += 1
            continue

        rows.append(
            {
                "question": question,
                "record_type": "csv",
                "expected_answer_contains": expected_terms[:3],
                "expected_source_contains": [source],
                "expected_chunk_contains": [str(card.get("chunk_id", ""))],
                "ground_truth": f"The intended interaction card is {interaction_id} for {canonical}.",
                "tags": [
                    "fbbp_semantic_hard",
                    "interaction_card_v2",
                    "paraphrase",
                    "hard_negative",
                    "no_explicit_id",
                    style,
                ],
            }
        )
        if len(rows) >= limit:
            break
    return rows


def build_pack(
    data_root: Path,
    output_path: Path,
    protein_limit: int,
    interaction_limit: int,
    *,
    style: str,
    protein_offset: int = 0,
    interaction_offset: int = 0,
) -> None:
    proteins = _load_jsonl(data_root / "protein_cards_v2.jsonl")
    interactions = _load_jsonl(data_root / "interaction_cards_v2.jsonl")
    rows = _interaction_rows(
        interactions,
        interaction_limit,
        style=style,
        offset=interaction_offset,
    ) + _protein_rows(
        proteins,
        protein_limit,
        style=style,
        offset=protein_offset,
    )
    question_counts = Counter(row["question"] for row in rows)
    duplicate_questions = sum(1 for count in question_counts.values() if count > 1)
    id_pattern = re.compile(r"\b(?:INT|PROT|TBP|STR|CMC)-\d+\b")
    id_in_question = sum(1 for row in rows if id_pattern.search(row["question"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "output_path": str(output_path),
        "samples": len(rows),
        "interaction_rows": sum(1 for row in rows if "interaction_card_v2" in row["tags"]),
        "protein_rows": sum(1 for row in rows if "protein_card_v2" in row["tags"]),
        "duplicate_question_groups": duplicate_questions,
        "id_in_question": id_in_question,
        "style": style,
        "protein_offset": protein_offset,
        "interaction_offset": interaction_offset,
        "purpose": (
            "Route-stress retrieval eval with limited identifier use."
            if style == "route_stress"
            else "Semantic-abstract retrieval eval with direct IDs and many exact names withheld."
        ),
    }
    (output_path.parent / f"{output_path.stem}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a semantic/paraphrase hard eval pack from FBBP v2 cards.")
    parser.add_argument("--data-root", default="data/schema_tables_rag_ready")
    parser.add_argument("--output", default="data/eval_packs/semantic_hard_eval_pack.jsonl")
    parser.add_argument("--protein-limit", type=int, default=50)
    parser.add_argument("--interaction-limit", type=int, default=100)
    parser.add_argument("--protein-offset", type=int, default=0)
    parser.add_argument("--interaction-offset", type=int, default=0)
    parser.add_argument("--style", choices=["route_stress", "semantic_abstract"], default="route_stress")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = repo_root / data_root
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_root / output_path

    build_pack(
        data_root=data_root,
        output_path=output_path,
        protein_limit=args.protein_limit,
        interaction_limit=args.interaction_limit,
        style=args.style,
        protein_offset=args.protein_offset,
        interaction_offset=args.interaction_offset,
    )


if __name__ == "__main__":
    main()
