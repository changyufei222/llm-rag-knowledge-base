from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


ID_SUFFIX = "_id"


def _normalize_scalar(value: Any) -> Any:
    if value is None:
        return None
    if pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        lowered = text.lower()
        if lowered in {"nan", "none", "null", "n/a"}:
            return None
        if lowered in {"true", "false"}:
            return lowered == "true"
        return text
    return value


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(lambda column: column.map(_normalize_scalar))


def _humanize(name: str) -> str:
    return name.replace("_", " ").strip().title()


def _render_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value)


def _display_or(value: Any, default: str = "n/a") -> str:
    rendered = _render_value(value).strip()
    return rendered or default


def _ordered_content_lines(row: dict[str, Any], *, skip_fields: set[str] | None = None) -> list[str]:
    skip_fields = skip_fields or set()
    lines: list[str] = []
    for key, value in row.items():
        if key in skip_fields or value in (None, "") or pd.isna(value):
            continue
        lines.append(f"{_humanize(key)}: {_render_value(value)}")
    return lines


def _sanitize_for_json(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, list):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize_for_json(item) for key, item in value.items()}
    return value


def _detect_primary_key(table_name: str, df: pd.DataFrame) -> str | None:
    candidates = [col for col in df.columns if col.endswith(ID_SUFFIX)]
    preferred = f"{table_name[:-1]}{ID_SUFFIX}" if table_name.endswith("s") else f"{table_name}{ID_SUFFIX}"
    if preferred in candidates and df[preferred].dropna().is_unique:
        return preferred
    for candidate in candidates:
        if df[candidate].dropna().is_unique:
            return candidate
    return None


def _table_map(schema_dir: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(schema_dir.glob("*.csv")):
        frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        tables[csv_path.stem] = _normalize_frame(frame)
    return tables


def _relationship_report(tables: dict[str, pd.DataFrame]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    primary_keys: dict[str, str] = {}
    pk_values: dict[str, set[str]] = {}
    for table_name, frame in tables.items():
        pk = _detect_primary_key(table_name, frame)
        if pk:
            primary_keys[table_name] = pk
            pk_values[table_name] = {str(v) for v in frame[pk].dropna().tolist() if v}

    relationships: dict[str, dict[str, Any]] = {}
    inferred_lookup: dict[str, str] = {}
    for table_name, frame in tables.items():
        for column in frame.columns:
            if not column.endswith(ID_SUFFIX):
                continue
            if column == primary_keys.get(table_name):
                continue

            non_null = [str(v) for v in frame[column].dropna().tolist() if v]
            if not non_null:
                continue

            best_target = None
            best_hits = -1
            for target_table, target_pk in primary_keys.items():
                hits = sum(1 for value in non_null if value in pk_values[target_table])
                if hits > best_hits:
                    best_hits = hits
                    best_target = (target_table, target_pk)

            if not best_target or best_hits <= 0:
                continue

            target_table, target_pk = best_target
            rel_key = f"{table_name}.{column} -> {target_table}.{target_pk}"
            orphan_count = sum(1 for value in non_null if value not in pk_values[target_table])
            relationships[rel_key] = {
                "source_table": table_name,
                "source_column": column,
                "target_table": target_table,
                "target_column": target_pk,
                "non_null_rows": len(non_null),
                "matched_rows": best_hits,
                "orphan_rows": orphan_count,
            }
            inferred_lookup[f"{table_name}.{column}"] = target_table

    return relationships, inferred_lookup


def _raw_records(tables: dict[str, pd.DataFrame], primary_keys: dict[str, str], inferred_lookup: dict[str, str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for table_name, frame in tables.items():
        pk_field = primary_keys.get(table_name)
        for idx, row in enumerate(frame.to_dict(orient="records")):
            pk_value = row.get(pk_field) if pk_field else None
            foreign_keys = {
                column: row.get(column)
                for column in row
                if column.endswith(ID_SUFFIX) and column != pk_field and row.get(column) not in (None, "") and not pd.isna(row.get(column))
            }
            skip_fields = {pk_field} if pk_field else set()
            body = _ordered_content_lines(row, skip_fields=skip_fields)
            header = [
                f"Table: {table_name}",
                f"Primary Key: {pk_field} = {pk_value}" if pk_field and pk_value else f"Row: {idx}",
            ]
            content = "\n".join([*header, *body]).strip()
            records.append(
                {
                    "source": f"{table_name}.csv",
                    "chunk_id": f"{table_name}:{pk_value or idx}",
                    "content": content,
                    "metadata": {
                        "record_type": "jsonl",
                        "card_type": "raw_row",
                        "table_name": table_name,
                        "primary_key_field": pk_field,
                        "primary_key_value": pk_value,
                        "foreign_keys": foreign_keys,
                        "foreign_key_targets": {key: inferred_lookup.get(f"{table_name}.{key}") for key in foreign_keys},
                    },
                }
            )
    return records


def _index_by(frame: pd.DataFrame, key: str) -> dict[str, list[dict[str, Any]]]:
    lookup: dict[str, list[dict[str, Any]]] = {}
    for row in frame.to_dict(orient="records"):
        value = row.get(key)
        if value in (None, ""):
            continue
        lookup.setdefault(str(value), []).append(row)
    return lookup


def _protein_cards(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    proteins = tables.get("proteins", pd.DataFrame())
    identifiers_by_protein = _index_by(tables.get("protein_identifiers", pd.DataFrame()), "protein_id")
    domains_by_protein = _index_by(tables.get("domains", pd.DataFrame()), "protein_id")
    annotations_by_protein = _index_by(tables.get("functional_annotations", pd.DataFrame()), "protein_id")
    interactions_by_domain = _index_by(tables.get("interactions", pd.DataFrame()), "domain_id")
    affinity_by_interaction = _index_by(tables.get("affinity_data", pd.DataFrame()), "interaction_id")
    structures_by_domain = _index_by(tables.get("structural_info", pd.DataFrame()), "domain_id")
    cmc_by_domain = _index_by(tables.get("cmc_data", pd.DataFrame()), "domain_id")

    cards: list[dict[str, Any]] = []
    for protein in proteins.to_dict(orient="records"):
        protein_id = protein.get("protein_id")
        if not protein_id:
            continue

        identifiers = identifiers_by_protein.get(str(protein_id), [])
        domains = domains_by_protein.get(str(protein_id), [])
        annotations = annotations_by_protein.get(str(protein_id), [])

        interaction_rows: list[dict[str, Any]] = []
        affinity_rows: list[dict[str, Any]] = []
        structure_rows: list[dict[str, Any]] = []
        cmc_rows: list[dict[str, Any]] = []

        for domain in domains:
            domain_id = domain.get("domain_id")
            if domain_id:
                interaction_rows.extend(interactions_by_domain.get(str(domain_id), []))
                structure_rows.extend(structures_by_domain.get(str(domain_id), []))
                cmc_rows.extend(cmc_by_domain.get(str(domain_id), []))
        for interaction in interaction_rows:
            interaction_id = interaction.get("interaction_id")
            if interaction_id:
                affinity_rows.extend(affinity_by_interaction.get(str(interaction_id), []))

        sections = [
            f"Protein Card: {protein.get('canonical_name') or protein_id}",
            f"Protein ID: {protein_id}",
            *_ordered_content_lines(protein, skip_fields={"protein_id"}),
        ]
        if identifiers:
            sections.append("Identifiers:")
            sections.extend(
                f"- {_display_or(row.get('id_type'))}: {_display_or(row.get('id_value'))} ({_display_or(row.get('status'), default='unknown')})"
                for row in identifiers
            )
        if domains:
            sections.append("Domains:")
            sections.extend(
                f"- {_display_or(row.get('domain_id'))}: {_display_or(row.get('domain_name'), default='unnamed')}; scaffold={_display_or(row.get('scaffold_type'))}; engineered={_display_or(row.get('is_engineered'), default='Unknown')}"
                for row in domains
            )
        if structure_rows:
            sections.append("Structures:")
            sections.extend(
                f"- {_display_or(row.get('structure_id'))}: method={_display_or(row.get('method'))}; flexibility={_display_or(row.get('flexibility_desc'))}"
                for row in structure_rows
            )
        if cmc_rows:
            sections.append("CMC / Developability:")
            sections.extend(
                f"- {_display_or(row.get('cmc_id'))}: expression={_display_or(row.get('expression_system'))}; oral={_display_or(row.get('oral_properties'))}; stability={_display_or(row.get('stability_rating'))}"
                for row in cmc_rows
            )
        if annotations:
            sections.append("Functional Annotations:")
            sections.extend(
                f"- {row.get('annotation_type')}: {row.get('annotation_value')}"
                for row in annotations
            )
        if interaction_rows:
            sections.append("Interactions:")
            sections.extend(
                f"- {_display_or(row.get('interaction_id'))}: class={_display_or(row.get('interaction_class'))}; inhibitory={_display_or(row.get('is_inhibitory'), default='Unknown')}"
                for row in interaction_rows
            )
        if affinity_rows:
            sections.append("Affinity:")
            sections.extend(
                f"- {_display_or(row.get('interaction_id'))}: {_display_or(row.get('value'))} {_render_value(row.get('unit')).strip()} ({_display_or(row.get('determination_method'), default='unknown')})".strip()
                for row in affinity_rows
            )

        cards.append(
            {
                "source": "protein_cards.jsonl",
                "chunk_id": f"protein:{protein_id}",
                "content": "\n".join(sections),
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "protein_card",
                    "protein_id": protein_id,
                    "domain_ids": [_sanitize_for_json(row.get("domain_id")) for row in domains if row.get("domain_id")],
                    "interaction_ids": [_sanitize_for_json(row.get("interaction_id")) for row in interaction_rows if row.get("interaction_id")],
                    "table_sources": [
                        name
                        for name, rows in (
                            ("proteins", [protein]),
                            ("protein_identifiers", identifiers),
                            ("domains", domains),
                            ("structural_info", structure_rows),
                            ("cmc_data", cmc_rows),
                            ("functional_annotations", annotations),
                            ("interactions", interaction_rows),
                            ("affinity_data", affinity_rows),
                        )
                        if rows
                    ],
                },
            }
        )
    return cards


def _interaction_cards(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    interactions = tables.get("interactions", pd.DataFrame())
    domains_by_id = {row.get("domain_id"): row for row in tables.get("domains", pd.DataFrame()).to_dict(orient="records") if row.get("domain_id")}
    proteins_by_id = {row.get("protein_id"): row for row in tables.get("proteins", pd.DataFrame()).to_dict(orient="records") if row.get("protein_id")}
    targets_by_variant = {row.get("target_variant_id"): row for row in tables.get("target_species_variants", pd.DataFrame()).to_dict(orient="records") if row.get("target_variant_id")}
    target_concepts = {row.get("target_concept_id"): row for row in tables.get("targets_conceptual", pd.DataFrame()).to_dict(orient="records") if row.get("target_concept_id")}
    affinities_by_interaction = _index_by(tables.get("affinity_data", pd.DataFrame()), "interaction_id")
    sources_by_id = {row.get("source_id"): row for row in tables.get("sources", pd.DataFrame()).to_dict(orient="records") if row.get("source_id")}

    cards: list[dict[str, Any]] = []
    for interaction in interactions.to_dict(orient="records"):
        interaction_id = interaction.get("interaction_id")
        if not interaction_id:
            continue

        domain = domains_by_id.get(interaction.get("domain_id"))
        protein = proteins_by_id.get(domain.get("protein_id")) if domain else None
        target_variant = targets_by_variant.get(interaction.get("target_variant_id"))
        target_concept = target_concepts.get(target_variant.get("target_concept_id")) if target_variant else None
        source = sources_by_id.get(interaction.get("source_id"))
        affinities = affinities_by_interaction.get(str(interaction_id), [])

        sections = [
            f"Interaction Card: {interaction_id}",
            f"Interaction ID: {interaction_id}",
            *_ordered_content_lines(interaction, skip_fields={"interaction_id"}),
        ]
        if domain:
            sections.append("Domain:")
            sections.extend(_ordered_content_lines(domain, skip_fields={"domain_id", "protein_id"}))
        if protein:
            sections.append("Protein:")
            sections.extend(_ordered_content_lines(protein, skip_fields={"protein_id", "sequence"}))
        if target_variant:
            sections.append("Target Variant:")
            sections.extend(_ordered_content_lines(target_variant, skip_fields={"target_variant_id", "target_concept_id"}))
        if target_concept:
            sections.append("Target Concept:")
            sections.extend(_ordered_content_lines(target_concept, skip_fields={"target_concept_id"}))
        if affinities:
            sections.append("Affinity:")
            sections.extend(
                f"- {_display_or(row.get('value'))} {_render_value(row.get('unit')).strip()} ({_display_or(row.get('determination_method'), default='unknown')})".strip()
                for row in affinities
            )
        if source:
            sections.append("Source:")
            sections.extend(_ordered_content_lines(source, skip_fields={"source_id"}))

        cards.append(
            {
                "source": "interaction_cards.jsonl",
                "chunk_id": f"interaction:{interaction_id}",
                "content": "\n".join(sections),
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card",
                    "interaction_id": interaction_id,
                    "domain_id": _sanitize_for_json(interaction.get("domain_id")),
                    "protein_id": _sanitize_for_json(protein.get("protein_id") if protein else None),
                    "target_variant_id": _sanitize_for_json(interaction.get("target_variant_id")),
                    "source_id": _sanitize_for_json(interaction.get("source_id")),
                    "table_sources": [
                        name
                        for name, present in (
                            ("interactions", True),
                            ("domains", bool(domain)),
                            ("proteins", bool(protein)),
                            ("target_species_variants", bool(target_variant)),
                            ("targets_conceptual", bool(target_concept)),
                            ("affinity_data", bool(affinities)),
                            ("sources", bool(source)),
                        )
                        if present
                    ],
                },
            }
        )
    return cards


def _protein_cards_v2(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    proteins = tables.get("proteins", pd.DataFrame())
    identifiers_by_protein = _index_by(tables.get("protein_identifiers", pd.DataFrame()), "protein_id")
    domains_by_protein = _index_by(tables.get("domains", pd.DataFrame()), "protein_id")
    annotations_by_protein = _index_by(tables.get("functional_annotations", pd.DataFrame()), "protein_id")
    interactions_by_domain = _index_by(tables.get("interactions", pd.DataFrame()), "domain_id")
    affinity_by_interaction = _index_by(tables.get("affinity_data", pd.DataFrame()), "interaction_id")
    structures_by_domain = _index_by(tables.get("structural_info", pd.DataFrame()), "domain_id")
    cmc_by_domain = _index_by(tables.get("cmc_data", pd.DataFrame()), "domain_id")

    cards: list[dict[str, Any]] = []
    for protein in proteins.to_dict(orient="records"):
        protein_id = protein.get("protein_id")
        if not protein_id:
            continue

        identifiers = identifiers_by_protein.get(str(protein_id), [])
        domains = domains_by_protein.get(str(protein_id), [])
        annotations = annotations_by_protein.get(str(protein_id), [])

        interaction_rows: list[dict[str, Any]] = []
        affinity_rows: list[dict[str, Any]] = []
        structure_rows: list[dict[str, Any]] = []
        cmc_rows: list[dict[str, Any]] = []
        target_variant_ids: list[str] = []

        for domain in domains:
            domain_id = domain.get("domain_id")
            if not domain_id:
                continue
            structure_rows.extend(structures_by_domain.get(str(domain_id), []))
            cmc_rows.extend(cmc_by_domain.get(str(domain_id), []))
            linked_interactions = interactions_by_domain.get(str(domain_id), [])
            interaction_rows.extend(linked_interactions)
            for interaction in linked_interactions:
                interaction_id = interaction.get("interaction_id")
                if interaction_id:
                    affinity_rows.extend(affinity_by_interaction.get(str(interaction_id), []))
                if interaction.get("target_variant_id"):
                    target_variant_ids.append(str(interaction["target_variant_id"]))

        sections = [
            f"Protein Centered Card: {protein.get('canonical_name') or protein_id}",
            "Identity",
            f"- Protein ID: {protein_id}",
            *[f"- {line}" for line in _ordered_content_lines(protein, skip_fields={"protein_id"})],
        ]

        if identifiers:
            sections.append("Identifier Summary")
            sections.extend(
                f"- {_display_or(row.get('id_type'))}: {_display_or(row.get('id_value'))} ({_display_or(row.get('status'), default='unknown')})"
                for row in identifiers
            )
        if domains:
            sections.append("Structure / Domain Summary")
            sections.extend(
                f"- Domain {_display_or(row.get('domain_id'))}: {_display_or(row.get('domain_name'), default='unnamed')} | scaffold={_display_or(row.get('scaffold_type'))} | engineered={_display_or(row.get('is_engineered'), default='Unknown')}"
                for row in domains
            )
        if structure_rows:
            sections.extend(
                f"- Structure {_display_or(row.get('structure_id'))}: method={_display_or(row.get('method'))} | flexibility={_display_or(row.get('flexibility_desc'))}"
                for row in structure_rows
            )
        if interaction_rows:
            sections.append("Interaction Summary")
            sections.extend(
                f"- Interaction {_display_or(row.get('interaction_id'))}: class={_display_or(row.get('interaction_class'))} | inhibitory={_display_or(row.get('is_inhibitory'), default='Unknown')}"
                for row in interaction_rows
            )
        if affinity_rows:
            sections.append("Affinity Summary")
            sections.extend(
                f"- {_display_or(row.get('interaction_id'))}: {_display_or(row.get('value'))} {_render_value(row.get('unit')).strip()} ({_display_or(row.get('determination_method'), default='unknown')})".strip()
                for row in affinity_rows
            )
        if cmc_rows:
            sections.append("Developability Summary")
            sections.extend(
                f"- {_display_or(row.get('cmc_id'))}: expression={_display_or(row.get('expression_system'))} | oral={_display_or(row.get('oral_properties'))} | stability={_display_or(row.get('stability_rating'))}"
                for row in cmc_rows
            )
        if annotations:
            sections.append("Functional Annotation Summary")
            sections.extend(
                f"- {_display_or(row.get('annotation_type'))}: {_display_or(row.get('annotation_value'))}"
                for row in annotations
            )
        sections.append("Evidence Trace")
        sections.append(
            "- Tables: " + ", ".join(
                name
                for name, rows in (
                    ("proteins", [protein]),
                    ("protein_identifiers", identifiers),
                    ("domains", domains),
                    ("structural_info", structure_rows),
                    ("cmc_data", cmc_rows),
                    ("functional_annotations", annotations),
                    ("interactions", interaction_rows),
                    ("affinity_data", affinity_rows),
                )
                if rows
            )
        )

        cards.append(
            {
                "source": "protein_cards_v2.jsonl",
                "chunk_id": f"protein-v2:{protein_id}",
                "content": "\n".join(sections),
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "protein_card_v2",
                    "query_center": "protein",
                    "protein_id": protein_id,
                    "canonical_name": _sanitize_for_json(protein.get("canonical_name")),
                    "organism": _sanitize_for_json(protein.get("organism")),
                    "interaction_ids": [_sanitize_for_json(row.get("interaction_id")) for row in interaction_rows if row.get("interaction_id")],
                    "domain_ids": [_sanitize_for_json(row.get("domain_id")) for row in domains if row.get("domain_id")],
                    "target_variant_ids": sorted(set(target_variant_ids)),
                    "has_affinity": bool(affinity_rows),
                    "has_cmc": bool(cmc_rows),
                    "has_structure": bool(structure_rows),
                    "has_functional_annotation": bool(annotations),
                    "table_sources": [
                        name
                        for name, rows in (
                            ("proteins", [protein]),
                            ("protein_identifiers", identifiers),
                            ("domains", domains),
                            ("structural_info", structure_rows),
                            ("cmc_data", cmc_rows),
                            ("functional_annotations", annotations),
                            ("interactions", interaction_rows),
                            ("affinity_data", affinity_rows),
                        )
                        if rows
                    ],
                },
            }
        )
    return cards


def _interaction_cards_v2(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    interactions = tables.get("interactions", pd.DataFrame())
    domains_by_id = {row.get("domain_id"): row for row in tables.get("domains", pd.DataFrame()).to_dict(orient="records") if row.get("domain_id")}
    proteins_by_id = {row.get("protein_id"): row for row in tables.get("proteins", pd.DataFrame()).to_dict(orient="records") if row.get("protein_id")}
    targets_by_variant = {row.get("target_variant_id"): row for row in tables.get("target_species_variants", pd.DataFrame()).to_dict(orient="records") if row.get("target_variant_id")}
    target_concepts = {row.get("target_concept_id"): row for row in tables.get("targets_conceptual", pd.DataFrame()).to_dict(orient="records") if row.get("target_concept_id")}
    affinities_by_interaction = _index_by(tables.get("affinity_data", pd.DataFrame()), "interaction_id")
    sources_by_id = {row.get("source_id"): row for row in tables.get("sources", pd.DataFrame()).to_dict(orient="records") if row.get("source_id")}

    cards: list[dict[str, Any]] = []
    for interaction in interactions.to_dict(orient="records"):
        interaction_id = interaction.get("interaction_id")
        if not interaction_id:
            continue

        domain = domains_by_id.get(interaction.get("domain_id"))
        protein = proteins_by_id.get(domain.get("protein_id")) if domain else None
        target_variant = targets_by_variant.get(interaction.get("target_variant_id"))
        target_concept = target_concepts.get(target_variant.get("target_concept_id")) if target_variant else None
        source = sources_by_id.get(interaction.get("source_id"))
        affinities = affinities_by_interaction.get(str(interaction_id), [])

        sections = [
            f"Interaction Centered Card: {interaction_id}",
            "Identity",
            f"- Interaction ID: {interaction_id}",
            *[f"- {line}" for line in _ordered_content_lines(interaction, skip_fields={"interaction_id"})],
        ]
        if protein:
            sections.append("Protein Context")
            sections.extend(
                f"- {line}" for line in _ordered_content_lines(protein, skip_fields={"protein_id", "sequence"})
            )
        if domain:
            sections.append("Domain Context")
            sections.extend(
                f"- {line}" for line in _ordered_content_lines(domain, skip_fields={"domain_id", "protein_id"})
            )
        if target_variant:
            sections.append("Target Context")
            sections.extend(
                f"- {line}" for line in _ordered_content_lines(target_variant, skip_fields={"target_variant_id", "target_concept_id"})
            )
        if target_concept:
            sections.extend(
                f"- {line}" for line in _ordered_content_lines(target_concept, skip_fields={"target_concept_id"})
            )
        sections.append("Affinity Summary")
        if affinities:
            sections.extend(
                f"- {_display_or(row.get('interaction_id'))}: {_display_or(row.get('value'))} {_render_value(row.get('unit')).strip()} ({_display_or(row.get('determination_method'), default='unknown')})".strip()
                for row in affinities
            )
        else:
            sections.append("- n/a")
        if source:
            sections.append("Source / Provenance")
            sections.extend(
                f"- {line}" for line in _ordered_content_lines(source, skip_fields={"source_id"})
            )
        sections.append("Evidence Trace")
        sections.append(
            "- Tables: " + ", ".join(
                name
                for name, present in (
                    ("interactions", True),
                    ("domains", bool(domain)),
                    ("proteins", bool(protein)),
                    ("target_species_variants", bool(target_variant)),
                    ("targets_conceptual", bool(target_concept)),
                    ("affinity_data", bool(affinities)),
                    ("sources", bool(source)),
                )
                if present
            )
        )

        cards.append(
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": f"interaction-v2:{interaction_id}",
                "content": "\n".join(sections),
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                    "query_center": "interaction",
                    "interaction_id": interaction_id,
                    "protein_id": _sanitize_for_json(protein.get("protein_id") if protein else None),
                    "domain_id": _sanitize_for_json(interaction.get("domain_id")),
                    "target_variant_id": _sanitize_for_json(interaction.get("target_variant_id")),
                    "target_concept_id": _sanitize_for_json(target_variant.get("target_concept_id") if target_variant else None),
                    "source_id": _sanitize_for_json(interaction.get("source_id")),
                    "has_affinity": bool(affinities),
                    "affinity_count": len(affinities),
                    "table_sources": [
                        name
                        for name, present in (
                            ("interactions", True),
                            ("domains", bool(domain)),
                            ("proteins", bool(protein)),
                            ("target_species_variants", bool(target_variant)),
                            ("targets_conceptual", bool(target_concept)),
                            ("affinity_data", bool(affinities)),
                            ("sources", bool(source)),
                        )
                        if present
                    ],
                },
            }
        )
    return cards


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records), encoding="utf-8")


def build_and_export_schema_tables(schema_dir: Path, output_dir: Path) -> dict[str, Any]:
    tables = _table_map(schema_dir)
    relationships, inferred_lookup = _relationship_report(tables)
    primary_keys = {table_name: _detect_primary_key(table_name, frame) for table_name, frame in tables.items()}

    raw_records = _raw_records(tables, primary_keys, inferred_lookup)
    protein_cards = _protein_cards(tables)
    interaction_cards = _interaction_cards(tables)
    protein_cards_v2 = _protein_cards_v2(tables)
    interaction_cards_v2 = _interaction_cards_v2(tables)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(raw_records, output_dir / "raw_records.jsonl")
    _write_jsonl(protein_cards, output_dir / "protein_cards.jsonl")
    _write_jsonl(interaction_cards, output_dir / "interaction_cards.jsonl")
    _write_jsonl(protein_cards_v2, output_dir / "protein_cards_v2.jsonl")
    _write_jsonl(interaction_cards_v2, output_dir / "interaction_cards_v2.jsonl")

    fk_report = {
        "relationships": relationships,
        "primary_keys": primary_keys,
    }
    (output_dir / "fk_report.json").write_text(json.dumps(fk_report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "schema_dir": str(schema_dir),
        "output_dir": str(output_dir),
        "table_count": len(tables),
        "raw_record_count": len(raw_records),
        "protein_card_count": len(protein_cards),
        "interaction_card_count": len(interaction_cards),
        "protein_card_v2_count": len(protein_cards_v2),
        "interaction_card_v2_count": len(interaction_cards_v2),
        "relationship_count": len(relationships),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
